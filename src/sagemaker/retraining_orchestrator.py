
import argparse
import os
import json
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import boto3


REGION = "us-east-1"
PIPELINE_NAME = "RadioLTEAndNRTrainingPipeline"
BUCKET = os.getenv("MODEL_BUCKET", "radio-mlops-example-not-configured")

DEFAULT_INPUTS = {
    "lte": (
        f"s3://{BUCKET}/datasets/raw/"
        "lte_radio_clean.csv"
    ),
    "nr": (
        f"s3://{BUCKET}/datasets/raw/"
        "nr_radio_clean.csv"
    ),
}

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


def get_client():
    return boto3.client(
        "sagemaker",
        region_name=REGION,
    )



def start_pipeline(client, args):
    parameters = [
        {
            "Name": "SplitMode",
            "Value": args.split_mode,
        },
        {
            "Name": "TrainRatio",
            "Value": str(args.train_ratio),
        },
        {
            "Name": "ModelVariant",
            "Value": args.model_variant,
        },
        {
            "Name": "InputLTE",
            "Value": args.input_lte,
        },
        {
            "Name": "InputNR",
            "Value": args.input_nr,
        },
    ]

    response = client.start_pipeline_execution(
        PipelineName=PIPELINE_NAME,
        PipelineParameters=parameters,
    )

    return response["PipelineExecutionArn"]



def wait_for_pipeline(
    client,
    execution_arn,
    interval=60,
):
    while True:
        response = client.describe_pipeline_execution(
            PipelineExecutionArn=execution_arn,
        )

        status = response["PipelineExecutionStatus"]

        print(
            f"[PIPELINE] Status: {status}",
            flush=True,
        )

        if status == "Succeeded":
            return response

        if status in ["Failed", "Stopped"]:
            raise RuntimeError(
                "Pipeline execution failed: "
                f"{response.get('FailureReason', status)}"
            )

        time.sleep(interval)


def get_execution_arn(execution_id):
    if execution_id.startswith("arn:aws:"):
        return execution_id

    account_id = boto3.client(
        "sts",
        region_name=REGION,
    ).get_caller_identity()["Account"]

    return (
        f"arn:aws:sagemaker:{REGION}:"
        f"{account_id}:pipeline/"
        f"{PIPELINE_NAME}/execution/"
        f"{execution_id}"
    )


def get_step_statuses(client, execution_arn):
    steps = []
    token = None

    while True:
        kwargs = {
            "PipelineExecutionArn": execution_arn,
            "MaxResults": 100,
        }

        if token:
            kwargs["NextToken"] = token

        response = client.list_pipeline_execution_steps(
            **kwargs
        )

        steps.extend(
            response.get(
                "PipelineExecutionSteps",
                [],
            )
        )

        token = response.get("NextToken")

        if not token:
            break

    return {
        step["StepName"]: step
        for step in steps
    }


def validate_pipeline_steps(steps):
    incomplete = [
        name
        for name in REQUIRED_STEPS
        if steps.get(name, {}).get("StepStatus")
        != "Succeeded"
    ]

    if incomplete:
        raise RuntimeError(
            "Missing or unsuccessful steps: "
            f"{incomplete}"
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
                f"{name} condition not satisfied: "
                f"{outcome!r}"
            )

    print(
        "\nAll 8 pipeline steps succeeded "
        "and both MAE conditions are True."
    )


def register_challengers(
    execution_id,
    dry_run=True,
):
    command = [
        sys.executable,
        "-m",
        "src.sagemaker.register_models",
        "--execution-id",
        execution_id,
        "--technology",
        "all",
    ]

    if dry_run:
        command.append("--dry-run")

    print("\n" + "=" * 60)
    print("CHALLENGER REGISTRATION")
    print("=" * 60)

    print("Execution ID:", execution_id)
    print(
        "Mode:",
        "DRY RUN" if dry_run else "REAL REGISTRATION",
    )

    subprocess.run(
        command,
        check=True,
    )

    return (
        "REGISTRATION_DRY_RUN_COMPLETED"
        if dry_run
        else "REGISTRATION_COMMAND_COMPLETED"
    )


def write_report(
    args,
    execution_arn,
    steps,
    registration_status,
):
    output_dir = Path(
        "data/retraining_runs"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    execution_id = execution_arn.rsplit(
        "/",
        1,
    )[-1]

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "pipeline_name": PIPELINE_NAME,
        "execution_arn": execution_arn,
        "execution_id": execution_id,
        "mode": (
            "EXISTING_EXECUTION"
            if args.register_existing
            else "NEW_EXECUTION"
        ),
        "steps": {
            name: {
                "status": step.get("StepStatus"),
                "condition_outcome": (
                    step.get("Metadata", {})
                    .get("Condition", {})
                    .get("Outcome")
                ),
            }
            for name, step in steps.items()
        },
        "pipeline_status": "Succeeded",
        "registration_status": registration_status,
        "promotion_status": "NOT_PROMOTED",
        "model_variant": args.model_variant if not args.register_existing else "FROM_EXISTING_EXECUTION",
    }

    if not args.register_existing:
        report["split_mode"] = args.split_mode
        report["train_ratio"] = args.train_ratio
        report["historical_demo_override"] = args.allow_historical_demo
        report["inputs"] = {
            "lte": args.input_lte,
            "nr": args.input_nr,
        }

    output_path = (
        output_dir / f"{execution_id}.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Radio MLOps retraining orchestrator"
        )
    )

    parser.add_argument(
        "--split-mode",
        choices=["historical", "dynamic"],
        default="historical",
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--model-variant",
        choices=["champion", "challenger"],
        default="challenger",
        help="Training configuration for new pipeline executions",
    )

    parser.add_argument(
        "--input-lte",
        default=DEFAULT_INPUTS["lte"],
    )

    parser.add_argument(
        "--input-nr",
        default=DEFAULT_INPUTS["nr"],
    )

    parser.add_argument(
        "--poll-interval",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--allow-historical-demo",
        action="store_true",
        help="Explicitly allow training on the original historical datasets for a demo",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Start a new SageMaker execution",
    )

    parser.add_argument(
        "--register-existing",
        type=str,
        default=None,
        metavar="EXECUTION_ID",
        help=(
            "Reuse an existing SageMaker "
            "pipeline execution"
        ),
    )

    parser.add_argument(
        "--register-models",
        action="store_true",
        help=(
            "Enable real model registration "
            "instead of dry-run"
        ),
    )

    args = parser.parse_args()

    if not 0 < args.train_ratio < 1:
        parser.error(
            "train-ratio must be between 0 and 1"
        )

    if args.poll_interval < 5:
        parser.error(
            "poll-interval must be >= 5 seconds"
        )

    if args.execute and args.register_existing:
        parser.error(
            "Cannot combine --execute "
            "and --register-existing"
        )

    if args.register_models and not (
        args.execute or args.register_existing
    ):
        parser.error(
            "--register-models requires "
            "--execute or --register-existing"
        )

    if args.execute and (
        args.input_lte == DEFAULT_INPUTS["lte"]
        and args.input_nr == DEFAULT_INPUTS["nr"]
        and not args.allow_historical_demo
    ):
        parser.error(
            "Historical default datasets detected. Supply new input URIs "
            "or explicitly use --allow-historical-demo for a controlled "
            "Challenger experiment (not production retraining)."
        )

    print("=" * 60)
    print("RADIO MLOPS - RETRAINING ORCHESTRATOR")
    print("=" * 60)

    print("Pipeline:", PIPELINE_NAME)
    print("Region:", REGION)

    if not args.execute and not args.register_existing:
        print("Split mode:", args.split_mode)
        print("Model variant:", args.model_variant)
        print("LTE input:", args.input_lte)
        print("NR input:", args.input_nr)

        print(
            "\nDRY RUN: no AWS training started."
        )
        return

    client = get_client()

    if args.register_existing:
        execution_arn = get_execution_arn(
            args.register_existing
        )

        print(
            "\nUsing existing execution:",
            execution_arn,
        )

    else:
        print("\nStarting SageMaker pipeline...")
        print("Split mode:", args.split_mode)
        print("Model variant:", args.model_variant)
        print("LTE input:", args.input_lte)
        print("NR input:", args.input_nr)

        execution_arn = start_pipeline(
            client,
            args,
        )

        print(
            "Pipeline started:",
            execution_arn,
        )

    response = wait_for_pipeline(
        client,
        execution_arn,
        interval=args.poll_interval,
    )

    if response["PipelineExecutionStatus"] != "Succeeded":
        raise RuntimeError(
            "Pipeline did not succeed."
        )

    steps = get_step_statuses(
        client,
        execution_arn,
    )

    validate_pipeline_steps(steps)

    execution_id = execution_arn.rsplit(
        "/",
        1,
    )[-1]

    registration_status = register_challengers(
        execution_id,
        dry_run=not args.register_models,
    )

    report_path = write_report(
        args,
        execution_arn,
        steps,
        registration_status,
    )

    print("\n" + "=" * 60)
    print("ORCHESTRATION COMPLETED")
    print("=" * 60)

    print("Execution ID:", execution_id)
    print("Pipeline status: Succeeded")
    print(
        "Registration status:",
        registration_status,
    )
    print("Promotion status: NOT_PROMOTED")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
