import argparse
import json
from pathlib import Path

import boto3
from sagemaker.workflow.fail_step import FailStep

from src.sagemaker import pipeline as base


REGION = base.REGION
BUCKET = base.BUCKET
ROLE = base.ROLE

PIPELINE_NAME = "RadioLTEAndNRSimulationPipeline"

OUTPUT_PREFIX = f"s3://{BUCKET}/simulation-output"
ORIGINAL_OUTPUT_PREFIX = f"s3://{BUCKET}/pipeline-output"

EXPECTED_STEPS = [
    "PrepareLTE",
    "TrainLTE",
    "EvaluateLTE",
    "CheckLTEMAE",
    "PrepareNR",
    "TrainNR",
    "EvaluateNR",
    "CheckNRMAE",
]


def replace_output_prefix(value):
    """Modifier les chemins de sortie dans la définition générée."""
    if isinstance(value, str):
        return value.replace(
            ORIGINAL_OUTPUT_PREFIX,
            OUTPUT_PREFIX,
        )

    if isinstance(value, list):
        return [replace_output_prefix(item) for item in value]

    if isinstance(value, dict):
        return {
            key: replace_output_prefix(item)
            for key, item in value.items()
        }

    return value


def build_definition():
    # Réutilise les étapes et les scripts actuels.
    # La génération peut charger les scripts de traitement sur S3.
    pipeline = base.build_pipeline()
    definition = json.loads(pipeline.definition())

    names = [step["Name"] for step in definition["Steps"]]

    if names != EXPECTED_STEPS:
        raise RuntimeError(
            f"Unexpected source pipeline steps: {names}"
        )

    definition = replace_output_prefix(definition)

    parameters = {
        parameter["Name"]: parameter
        for parameter in definition["Parameters"]
    }

    required_parameters = {
        "SplitMode",
        "TrainRatio",
        "ModelVariant",
        "InputLTE",
        "InputNR",
    }

    if not required_parameters.issubset(parameters):
        raise RuntimeError("Missing required pipeline parameters")

    parameters["SplitMode"]["DefaultValue"] = "dynamic"
    parameters["TrainRatio"]["DefaultValue"] = "0.8"
    parameters["ModelVariant"]["DefaultValue"] = "challenger"

    # Empêcher l'utilisation accidentelle des données historiques
    # par omission des paramètres d'entrée.
    for tech in ("lte", "nr"):
        parameters[f"Input{tech.upper()}"]["DefaultValue"] = (
            f"s3://{BUCKET}/simulation-input-required/"
            f"{tech}_radio_clean.csv"
        )

    for tech in ("LTE", "NR"):
        condition = next(
            step
            for step in definition["Steps"]
            if step["Name"] == f"Check{tech}MAE"
        )

        if condition["Type"] != "Condition":
            raise RuntimeError(f"Check{tech}MAE is not a condition")

        arguments = condition["Arguments"]

        if arguments.get("IfSteps") or arguments.get("ElseSteps"):
            raise RuntimeError(
                f"Check{tech}MAE already has non-empty branches"
            )

        threshold = base.MAE_THRESHOLDS[tech.lower()]

        fail_step = FailStep(
            name=f"Reject{tech}Simulation",
            error_message=(
                f"{tech} simulation rejected: MAE exceeds "
                f"the configured threshold {threshold}"
            ),
        )

        arguments["ElseSteps"] = [fail_step.to_request()]

    serialized = json.dumps(definition)

    if ORIGINAL_OUTPUT_PREFIX in serialized:
        raise RuntimeError("Original output prefix remains")

    if OUTPUT_PREFIX not in serialized:
        raise RuntimeError("Simulation output prefix missing")

    if "Execution.PipelineExecutionId" not in serialized:
        raise RuntimeError("Execution output isolation missing")

    return definition


def register_pipeline(definition):
    client = boto3.client("sagemaker", region_name=REGION)

    # Lister les noms évite d'interpréter une erreur d'autorisation
    # comme une absence du pipeline.
    exists = False

    for page in client.get_paginator("list_pipelines").paginate(
        PipelineNamePrefix=PIPELINE_NAME
    ):
        if any(
            item["PipelineName"] == PIPELINE_NAME
            for item in page.get("PipelineSummaries", [])
        ):
            exists = True
            break

    if exists:
        for page in client.get_paginator(
            "list_pipeline_executions"
        ).paginate(PipelineName=PIPELINE_NAME):
            if any(
                item["PipelineExecutionStatus"]
                in ("Executing", "Stopping")
                for item in page.get(
                    "PipelineExecutionSummaries", []
                )
            ):
                raise RuntimeError(
                    "Simulation pipeline is currently running"
                )

    kwargs = {
        "PipelineName": PIPELINE_NAME,
        "PipelineDefinition": json.dumps(definition),
        "RoleArn": ROLE,
        "PipelineDescription": (
            "Simulation-only Challenger training and evaluation. "
            "No model registration or promotion step."
        ),
        "ParallelismConfiguration": {
            "MaxParallelExecutionSteps": 1,
        },
    }

    if exists:
        response = client.update_pipeline(**kwargs)
    else:
        response = client.create_pipeline(**kwargs)

    deployed = client.describe_pipeline(
        PipelineName=PIPELINE_NAME
    )

    if json.loads(deployed["PipelineDefinition"]) != definition:
        raise RuntimeError(
            "Registered definition differs from generated definition"
        )

    return {
        "status": "SIMULATION_PIPELINE_REGISTERED",
        "pipeline_name": PIPELINE_NAME,
        "pipeline_arn": response["PipelineArn"],
        "pipeline_version_id": response.get("PipelineVersionId"),
        "output_prefix": OUTPUT_PREFIX,
        "training_started": False,
        "promotion_enabled": False,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the isolated simulation pipeline"
    )
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()

    definition = build_definition()

    output_dir = Path("data/simulation_pipeline")
    output_dir.mkdir(parents=True, exist_ok=True)

    definition_path = output_dir / "definition.json"
    definition_path.write_text(
        json.dumps(definition, indent=2),
        encoding="utf-8",
    )

    print("SIMULATION_DEFINITION_READY")
    print("Definition:", definition_path)
    print("Pipeline:", PIPELINE_NAME)
    print("Outputs:", OUTPUT_PREFIX)
    print("MAE thresholds:", base.MAE_THRESHOLDS)

    if args.register:
        result = register_pipeline(definition)
        print(json.dumps(result, indent=2))
    else:
        print("Pipeline not registered. Use --register.")


if __name__ == "__main__":
    main()