import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3

from src.sagemaker.validate_incoming_batch import (
    BUCKET,
    validate_batch,
)


REGION = "us-east-1"
PIPELINE_NAME = "RadioLTEAndNRSimulationPipeline"

REQUIRED_STEPS = [
    "PrepareLTE",
    "TrainLTE",
    "EvaluateLTE",
    "CheckLTEMAE",
    "PrepareNR",
    "TrainNR",
    "EvaluateNR",
    "CheckNRMAE",
]


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def get_steps(client, execution_arn):
    steps = {}

    for page in client.get_paginator(
        "list_pipeline_execution_steps"
    ).paginate(PipelineExecutionArn=execution_arn):
        for step in page.get("PipelineExecutionSteps", []):
            steps[step["StepName"]] = step

    return steps


def summarize_steps(steps):
    return {
        name: {
            "status": step.get("StepStatus"),
            "failure_reason": step.get("FailureReason"),
            "condition_outcome": (
                step.get("Metadata", {})
                .get("Condition", {})
                .get("Outcome")
            ),
            "metadata": step.get("Metadata", {}),
        }
        for name, step in steps.items()
    }


def check_success(steps):
    missing = [
        name
        for name in REQUIRED_STEPS
        if steps.get(name, {}).get("StepStatus") != "Succeeded"
    ]

    if missing:
        raise RuntimeError(
            f"Missing or unsuccessful steps: {missing}"
        )

    for name in ("CheckLTEMAE", "CheckNRMAE"):
        outcome = (
            steps[name]
            .get("Metadata", {})
            .get("Condition", {})
            .get("Outcome")
        )

        if outcome != "True":
            raise RuntimeError(
                f"Quality condition failed: {name}={outcome!r}"
            )



def get_latest_pipeline_version(client):
    versions = []

    for page in client.get_paginator(
        "list_pipeline_versions"
    ).paginate(PipelineName=PIPELINE_NAME):
        versions.extend(
            item["PipelineVersionId"]
            for item in page.get("PipelineVersionSummaries", [])
        )

    if not versions:
        raise RuntimeError("No registered pipeline version found")

    return max(versions)


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a simulation Challenger"
    )
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument(
        "--max-wait-minutes",
        type=int,
        default=180,
    )

    args = parser.parse_args()

    if (
        not math.isfinite(args.train_ratio)
        or not 0 < args.train_ratio < 1
    ):
        parser.error("train-ratio must be between 0 and 1")

    if args.poll_interval < 5:
        parser.error("poll-interval must be at least 5")

    if args.max_wait_minutes < 1:
        parser.error("max-wait-minutes must be positive")

    workdir = (
        Path("data/simulation_validation") / args.batch_id
    )

    print("Validating simulation batch...", flush=True)

    validation = validate_batch(
        batch_id=args.batch_id,
        workdir=workdir,
    )

    policy = validation["training_policy"]

    if not (
        validation["valid"]
        and validation["training_eligible"]
        and policy["simulation_validation_passed"]
    ):
        print(json.dumps(validation, indent=2))
        raise RuntimeError(
            "Batch is not eligible for this simulation test"
        )

    inputs = {
        tech: (
            f"s3://{BUCKET}/datasets/incoming/"
            f"{args.batch_id}/{tech}_radio_clean.csv"
        )
        for tech in ("lte", "nr")
    }

    client = boto3.client("sagemaker", region_name=REGION)

    pipeline = client.describe_pipeline(
        PipelineName=PIPELINE_NAME
    )

    definition = json.loads(pipeline["PipelineDefinition"])
    version = get_latest_pipeline_version(client)

    # Lire la definition de la version qui sera effectivement lancee.
    pipeline = client.describe_pipeline(
        PipelineName=PIPELINE_NAME,
        PipelineVersionId=version,
    )
    definition = json.loads(pipeline["PipelineDefinition"])

    print(f"Simulation pipeline version: {version}", flush=True)

    actual_steps = [
        step["Name"] for step in definition["Steps"]
    ]

    if actual_steps != REQUIRED_STEPS:
        raise RuntimeError(
            "Unexpected simulation pipeline definition"
        )

    if f"s3://{BUCKET}/simulation-output" not in json.dumps(
        definition
    ):
        raise RuntimeError("Simulation output prefix missing")

    parameters = {
        "SplitMode": "dynamic",
        "TrainRatio": str(args.train_ratio),
        "ModelVariant": "challenger",
        "InputLTE": inputs["lte"],
        "InputNR": inputs["nr"],
    }

    request_identity = {
        "pipeline": PIPELINE_NAME,
        "version": version,
        "batch_id": args.batch_id,
        "parameters": parameters,
        "sha256": {
            tech: validation["datasets"][tech]["sha256"]
            for tech in ("lte", "nr")
        },
    }

    token = hashlib.sha256(
        json.dumps(
            request_identity,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_name": PIPELINE_NAME,
        "pipeline_version": version,
        "batch_id": args.batch_id,
        "model_variant": "challenger",
        "parameters": parameters,
        "request_token": token,
        "simulation": True,
        "registration_status": "NOT_REQUESTED",
        "promotion_status": "NOT_PROMOTED",
        "production_training_authorized": False,
        "status": "READY",
    }

    report_path = (
        Path("data/simulation_runs")
        / f"{args.batch_id}-{token[:12]}.json"
    )
    save_report(report_path, report)

    print(json.dumps(report, indent=2), flush=True)

    if not args.execute:
        print("DRY_RUN: no SageMaker execution started.")
        print("Report:", report_path)
        return

    response = client.start_pipeline_execution(
        PipelineName=PIPELINE_NAME,
        PipelineVersionId=version,
        PipelineParameters=[
            {"Name": name, "Value": value}
            for name, value in parameters.items()
        ],
        ClientRequestToken=token,
        PipelineExecutionDisplayName=f"sim-{token[:20]}",
        PipelineExecutionDescription=(
            f"Simulation Challenger for {args.batch_id}; "
            "no registration or promotion."
        ),
        ParallelismConfiguration={
            "MaxParallelExecutionSteps": 1,
        },
    )

    execution_arn = response["PipelineExecutionArn"]

    report["execution_arn"] = execution_arn
    report["status"] = "STARTED"
    save_report(report_path, report)

    print("EXECUTION ARN:", execution_arn, flush=True)
    print("Report:", report_path, flush=True)

    deadline = time.monotonic() + args.max_wait_minutes * 60

    while time.monotonic() < deadline:
        execution = client.describe_pipeline_execution(
            PipelineExecutionArn=execution_arn
        )

        status = execution["PipelineExecutionStatus"]
        steps = get_steps(client, execution_arn)

        report["status"] = status
        report["updated_at"] = datetime.now(
            timezone.utc
        ).isoformat()
        report["failure_reason"] = execution.get(
            "FailureReason"
        )
        report["steps"] = summarize_steps(steps)

        save_report(report_path, report)

        print(f"\nPIPELINE: {status}", flush=True)
        for name, step in steps.items():
            print(
                f"  {name}: {step.get('StepStatus')}",
                flush=True,
            )

        if status == "Succeeded":
            check_success(steps)

            report["quality_gates_passed"] = True
            save_report(report_path, report)

            print("\nSIMULATION_CHALLENGER_TRAINED_AND_EVALUATED")
            print("Both MAE conditions passed.")
            print("Champion comparison: NOT YET PERFORMED")
            print("Promotion: NOT_PROMOTED")
            print("Report:", report_path)
            return

        if status in ("Failed", "Stopped"):
            raise RuntimeError(
                f"Pipeline {status}: "
                f"{execution.get('FailureReason', 'See report')}"
            )

        time.sleep(args.poll_interval)

    raise RuntimeError(
        "Local monitoring timeout. The AWS execution may still "
        f"be running: {execution_arn}. Report: {report_path}"
    )


if __name__ == "__main__":
    main()