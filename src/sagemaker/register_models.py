
import argparse
import hashlib
import io
import tarfile
import json
import math
import os
import re
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

from src.sagemaker.dataset_provenance import (
    validate_dataset_provenance,
)


BUCKET = os.environ["MODEL_BUCKET"]
REGION = os.getenv("AWS_REGION", "us-east-1")

TECHNOLOGIES = ("lte", "nr")
VERSION_PATTERN = re.compile(r"^v([1-9][0-9]*)$")


def s3_client():
    return boto3.client("s3", region_name=REGION)


def sagemaker_client():
    return boto3.client("sagemaker", region_name=REGION)


def read_json(s3, key):
    response = s3.get_object(
        Bucket=BUCKET,
        Key=key,
    )
    return json.loads(response["Body"].read())


def object_exists(s3, key):
    try:
        s3.head_object(Bucket=BUCKET, Key=key)
        return True
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        if code in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def get_pipeline_steps(sm, execution_arn):
    steps = {}
    paginator = sm.get_paginator(
        "list_pipeline_execution_steps"
    )

    for page in paginator.paginate(
        PipelineExecutionArn=execution_arn
    ):
        for step in page["PipelineExecutionSteps"]:
            steps[step["StepName"]] = step

    return steps


def get_training_job(sm, steps, technology):
    step_name = f"Train{technology.upper()}"
    step = steps.get(step_name)

    if not step or step["StepStatus"] != "Succeeded":
        raise RuntimeError(
            f"{step_name} is missing or unsuccessful"
        )

    arn = step["Metadata"]["TrainingJob"]["Arn"]
    job_name = arn.rsplit("/", 1)[-1]

    description = sm.describe_training_job(
        TrainingJobName=job_name
    )

    if description["TrainingJobStatus"] != "Completed":
        raise RuntimeError(
            f"Training job not completed: {job_name}"
        )

    return (
        job_name,
        description["ModelArtifacts"]["S3ModelArtifacts"],
    )


def get_evaluation(sm, s3, steps, technology):
    step_name = f"Evaluate{technology.upper()}"
    step = steps.get(step_name)

    if not step or step["StepStatus"] != "Succeeded":
        raise RuntimeError(
            f"{step_name} is missing or unsuccessful"
        )

    arn = step["Metadata"]["ProcessingJob"]["Arn"]
    job_name = arn.rsplit("/", 1)[-1]

    description = sm.describe_processing_job(
        ProcessingJobName=job_name
    )

    if description["ProcessingJobStatus"] != "Completed":
        raise RuntimeError(
            f"Evaluation job not completed: {job_name}"
        )

    outputs = description[
        "ProcessingOutputConfig"
    ]["Outputs"]

    evaluation_outputs = [
        item
        for item in outputs
        if item["OutputName"] == "evaluation"
    ]

    if len(evaluation_outputs) != 1:
        raise RuntimeError(
            f"Expected one evaluation output: {job_name}"
        )

    prefix = evaluation_outputs[0]["S3Output"][
        "S3Uri"
    ].rstrip("/")

    expected_prefix = f"s3://{BUCKET}/"

    if not prefix.startswith(expected_prefix):
        raise RuntimeError(
            f"Unexpected evaluation bucket: {prefix}"
        )

    key = (
        prefix[len(expected_prefix):]
        + "/evaluation.json"
    )

    evaluation = read_json(s3, key)

    if evaluation.get("technology") != technology.upper():
        raise ValueError("Evaluation technology mismatch")

    if evaluation.get("dataset") != (
        "chronological_validation"
    ):
        raise ValueError(
            "Unexpected evaluation dataset"
        )

    if evaluation.get("model_status") != (
        "evaluated_not_promoted"
    ):
        raise ValueError(
            "Unexpected evaluation model status"
        )

    metrics = evaluation["metrics"]
    required = ("mae", "rmse", "r2")

    for name in required:
        value = metrics.get(name)

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Invalid evaluation metric: {name}"
            )

    n_samples = evaluation.get("n_samples")

    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, int)
        or n_samples <= 0
    ):
        raise ValueError("Invalid evaluation sample count")

    if metrics["mae"] < 0 or metrics["rmse"] < 0:
        raise ValueError("Negative error metric")

    return {
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "n_samples": n_samples,
    }


def parse_s3_uri(uri):
    prefix = f"s3://{BUCKET}/"

    if not uri.startswith(prefix):
        raise ValueError(
            f"Unexpected model bucket: {uri}"
        )

    return uri[len(prefix):]


def list_registered_versions(s3, technology):
    prefix = (
        f"model-registry/{technology}/versions/"
    )

    paginator = s3.get_paginator("list_objects_v2")
    versions = set()

    for page in paginator.paginate(
        Bucket=BUCKET,
        Prefix=prefix,
    ):
        for item in page.get("Contents", []):
            remainder = item["Key"][len(prefix):]
            version = remainder.split("/", 1)[0]

            match = VERSION_PATTERN.fullmatch(version)

            if match:
                versions.add(int(match.group(1)))

    return sorted(versions)



def calculate_model_content_sha256(archive_bytes):
    """Hash the serialized model inside a SageMaker TAR archive."""
    with tarfile.open(
        fileobj=io.BytesIO(archive_bytes),
        mode="r:gz",
    ) as archive:
        members = [
            member
            for member in archive.getmembers()
            if member.isfile()
            and member.name.lower().endswith(
                (".joblib", ".pkl")
            )
        ]

        if len(members) != 1:
            raise ValueError(
                "Expected exactly one serialized model, "
                f"found {len(members)}"
            )

        model_file = archive.extractfile(members[0])

        if model_file is None:
            raise ValueError("Cannot extract model")

        model_bytes = model_file.read()

    return hashlib.sha256(model_bytes).hexdigest()


def find_existing_artifact(
    s3, technology, archive_sha256, content_sha256
):
    versions = list_registered_versions(s3, technology)

    for number in versions:
        version = f"v{number}"
        prefix = (
            f"model-registry/{technology}/"
            f"versions/{version}"
        )
        metadata_key = f"{prefix}/metadata.json"
        model_key = f"{prefix}/model.tar.gz"

        if not object_exists(s3, metadata_key):
            raise RuntimeError(
                f"Incomplete registered version: {version}"
            )

        metadata = read_json(s3, metadata_key)

        if not object_exists(s3, model_key):
            raise RuntimeError(
                f"Missing registered model: {version}"
            )

        response = s3.get_object(
            Bucket=BUCKET,
            Key=model_key,
        )
        existing_archive = response["Body"].read()

        actual_archive_sha256 = hashlib.sha256(
            existing_archive
        ).hexdigest()

        if metadata.get("sha256") != actual_archive_sha256:
            raise RuntimeError(
                f"Archive integrity mismatch: "
                f"{technology}/{version}"
            )

        existing_content_sha256 = (
            calculate_model_content_sha256(
                existing_archive
            )
        )

        stored_content_sha256 = metadata.get(
            "model_content_sha256"
        )

        if (
            stored_content_sha256 is not None
            and stored_content_sha256
            != existing_content_sha256
        ):
            raise RuntimeError(
                f"Model content integrity mismatch: "
                f"{technology}/{version}"
            )

        if existing_content_sha256 == content_sha256:
            return version

    return None


def next_version(s3, technology):
    versions = list_registered_versions(
        s3, technology
    )

    return f"v{max(versions, default=0) + 1}"


def register_model(
    sm,
    s3,
    execution_id,
    execution_arn,
    steps,
    technology,
    dry_run,
):
    print(f"\n{'=' * 60}")
    print(f"TECHNOLOGY: {technology.upper()}")
    print(f"{'=' * 60}")

    training_job, model_uri = get_training_job(
        sm, steps, technology
    )

    metrics = get_evaluation(
        sm, s3, steps, technology
    )

    provenance = validate_dataset_provenance(
        sm=sm,
        s3=s3,
        steps=steps,
        technology=technology,
        training_job_name=training_job,
    )

    print(
        "Dataset provenance:",
        provenance["verification_status"],
    )

    source_key = parse_s3_uri(model_uri)

    model_bytes = s3.get_object(
        Bucket=BUCKET,
        Key=source_key,
    )["Body"].read()

    model_sha256 = hashlib.sha256(
        model_bytes
    ).hexdigest()

    model_content_sha256 = (
        calculate_model_content_sha256(model_bytes)
    )

    existing = find_existing_artifact(
        s3,
        technology,
        model_sha256,
        model_content_sha256,
    )

    print(f"Training job: {training_job}")
    print(f"Source: {model_uri}")
    print(f"SHA256: {model_sha256}")
    print(f"MAE: {metrics['mae']:.6f}")
    print(f"RMSE: {metrics['rmse']:.6f}")
    print(f"R2: {metrics['r2']:.6f}")

    if existing:
        print(
            f"ALREADY REGISTERED: {existing}"
        )
        print("No new version will be created.")
        return

    version = next_version(s3, technology)

    prefix = (
        f"model-registry/{technology}/"
        f"versions/{version}"
    )

    model_key = f"{prefix}/model.tar.gz"
    metadata_key = f"{prefix}/metadata.json"

    metadata = {
        "technology": technology.upper(),
        "algorithm": "XGBoost",
        "version": version,
        "status": "candidate",
        "validation_status": (
            "chronological_validation_only"
        ),
        "pipeline_execution_id": execution_id,
        "pipeline_execution_arn": execution_arn,
        "training_job": training_job,
        "source_model_s3_uri": model_uri,
        "model_s3_uri": (
            f"s3://{BUCKET}/{model_key}"
        ),
        "sha256": model_sha256,
        "model_content_sha256": model_content_sha256,
        "validation_metrics": metrics,
        "dataset_provenance": provenance,
        "registered_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    print(f"Next version: {version}")

    if dry_run:
        print("DRY RUN: no S3 writes")
        print(json.dumps(metadata, indent=2))
        return

    # The model object is created conditionally.
    # Existing versions are never overwritten.
    s3.put_object(
        Bucket=BUCKET,
        Key=model_key,
        Body=model_bytes,
        ContentType="application/gzip",
        IfNoneMatch="*",
    )

    s3.put_object(
        Bucket=BUCKET,
        Key=metadata_key,
        Body=json.dumps(
            metadata, indent=2
        ).encode("utf-8"),
        ContentType="application/json",
        IfNoneMatch="*",
    )

    print(f"REGISTERED: {version}")
    print(f"Model: s3://{BUCKET}/{model_key}")
    print(f"Metadata: s3://{BUCKET}/{metadata_key}")
    print("Champion pointer unchanged.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execution-id",
        required=True,
    )

    parser.add_argument(
        "--pipeline-name",
        default="RadioLTEAndNRTrainingPipeline",
    )

    parser.add_argument(
        "--technology",
        choices=("lte", "nr", "all"),
        default="all",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    execution_arn = (
        f"arn:aws:sagemaker:{REGION}:"
        f"{boto3.client('sts').get_caller_identity()['Account']}"
        f":pipeline/{args.pipeline_name}"
        f"/execution/{args.execution_id}"
    )

    sm = sagemaker_client()
    s3 = s3_client()

    execution = sm.describe_pipeline_execution(
        PipelineExecutionArn=execution_arn
    )

    if execution["PipelineExecutionStatus"] != "Succeeded":
        raise RuntimeError(
            "Pipeline execution has not succeeded"
        )

    steps = get_pipeline_steps(
        sm, execution_arn
    )

    technologies = (
        TECHNOLOGIES
        if args.technology == "all"
        else (args.technology,)
    )

    for technology in technologies:
        register_model(
            sm,
            s3,
            args.execution_id,
            execution_arn,
            steps,
            technology,
            args.dry_run,
        )


if __name__ == "__main__":
    main()
