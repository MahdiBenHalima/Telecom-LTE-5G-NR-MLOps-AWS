
import hashlib
import json
import re
from urllib.parse import urlparse


REQUIRED_HASHES = (
    "input_sha256",
    "train_sha256",
    "evaluation_sha256",
)

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def parse_s3_uri(uri):
    """Parse and validate an S3 object URI."""

    if not isinstance(uri, str):
        raise ValueError("S3 URI must be a string")

    parsed = urlparse(uri)

    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or not parsed.path.lstrip("/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"Invalid S3 URI: {uri}")

    return parsed.netloc, parsed.path.lstrip("/")


def sha256_s3_object(s3, uri):
    """Calculate SHA256 without loading the whole file into RAM."""

    bucket, key = parse_s3_uri(uri)

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    digest = hashlib.sha256()
    body = response["Body"]

    try:
        while True:
            chunk = body.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    finally:
        body.close()

    return digest.hexdigest()


def get_prepare_job(sm, steps, technology):
    """Retrieve the successful SageMaker preparation job."""

    step_name = f"Prepare{technology.upper()}"
    step = steps.get(step_name)

    if (
        not step
        or step.get("StepStatus") != "Succeeded"
    ):
        raise RuntimeError(
            f"{step_name} did not succeed"
        )

    job_arn = (
        step["Metadata"]["ProcessingJob"]["Arn"]
    )

    job_name = job_arn.rsplit("/", 1)[-1]

    job = sm.describe_processing_job(
        ProcessingJobName=job_name
    )

    if job["ProcessingJobStatus"] != "Completed":
        raise RuntimeError(
            f"{step_name} job not completed"
        )

    return job


def get_prepare_output(sm, steps, technology):
    """Find the prepared output location in S3."""

    job = get_prepare_job(
        sm,
        steps,
        technology,
    )

    outputs = job[
        "ProcessingOutputConfig"
    ]["Outputs"]

    prepared = [
        output
        for output in outputs
        if output.get("OutputName") == "prepared"
    ]

    if len(prepared) != 1:
        raise RuntimeError(
            f"Expected exactly one prepared output "
            f"for {technology.upper()}"
        )

    uri = prepared[0]["S3Output"]["S3Uri"]

    return uri.rstrip("/")


def validate_raw_input_provenance(
    sm,
    s3,
    steps,
    technology,
    expected_sha256,
):
    """Verify the raw dataset supplied to the preparation job."""

    job = get_prepare_job(
        sm,
        steps,
        technology,
    )

    inputs = job.get("ProcessingInputs", [])

    candidates = []

    expected_filename = (
        f"{technology.lower()}_radio_clean.csv"
    )

    for item in inputs:
        s3_input = item.get("S3Input", {})
        uri = s3_input.get("S3Uri")

        if not isinstance(uri, str):
            continue

        if uri.rstrip("/").endswith(
            "/" + expected_filename
        ):
            candidates.append(uri)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one raw dataset input "
            f"for {technology.upper()}, "
            f"found {len(candidates)}"
        )

    raw_uri = candidates[0]

    actual_sha256 = sha256_s3_object(
        s3,
        raw_uri,
    )

    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"{technology.upper()}: "
            "raw input SHA256 mismatch"
        )

    return {
        "raw_input_s3_uri": raw_uri,
        "input_sha256": actual_sha256,
    }


def validate_training_input(
    sm,
    training_job_name,
    expected_train_uri,
):
    """Ensure SageMaker trained on the verified CSV."""

    training_job = sm.describe_training_job(
        TrainingJobName=training_job_name
    )

    if (
        training_job["TrainingJobStatus"]
        != "Completed"
    ):
        raise RuntimeError(
            "Training job not completed"
        )

    channels = [
        channel
        for channel in training_job[
            "InputDataConfig"
        ]
        if channel.get("ChannelName") == "train"
    ]

    if len(channels) != 1:
        raise RuntimeError(
            "Expected exactly one train channel"
        )

    actual_training_uri = (
        channels[0]
        ["DataSource"]
        ["S3DataSource"]
        ["S3Uri"]
    )

    if actual_training_uri != expected_train_uri:
        raise RuntimeError(
            "Training job input does not match "
            "the verified preparation output"
        )

    return actual_training_uri


def validate_dataset_provenance(
    sm,
    s3,
    steps,
    technology,
    training_job_name,
):
    """
    Validate complete dataset provenance.

    Checks:
    - Successful SageMaker preparation
    - Valid preparation summary
    - Raw dataset SHA256
    - Training dataset SHA256
    - Evaluation dataset SHA256
    - Actual SageMaker training input
    """

    technology = technology.lower()

    if technology not in ("lte", "nr"):
        raise ValueError(
            f"Unsupported technology: {technology}"
        )

    prefix = get_prepare_output(
        sm,
        steps,
        technology,
    )

    summary_uri = f"{prefix}/summary.json"

    bucket, key = parse_s3_uri(summary_uri)

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    body = response["Body"]

    try:
        summary = json.loads(body.read())
    finally:
        body.close()

    if (
        summary.get("technology")
        != technology.upper()
    ):
        raise ValueError(
            "Preparation technology mismatch"
        )

    if (
        summary.get("status")
        != "prepared_not_trained"
    ):
        raise ValueError(
            "Unexpected preparation status"
        )

    for field in REQUIRED_HASHES:
        value = summary.get(field)

        if (
            not isinstance(value, str)
            or SHA256_PATTERN.fullmatch(value) is None
        ):
            raise ValueError(
                f"Missing or invalid provenance: {field}"
            )

    train_uri = f"{prefix}/train.csv"
    evaluation_uri = f"{prefix}/evaluation.csv"

    # Verify the two prepared datasets.

    actual_train_sha256 = sha256_s3_object(
        s3,
        train_uri,
    )

    if (
        actual_train_sha256
        != summary["train_sha256"]
    ):
        raise RuntimeError(
            "Train dataset SHA256 mismatch"
        )

    actual_evaluation_sha256 = sha256_s3_object(
        s3,
        evaluation_uri,
    )

    if (
        actual_evaluation_sha256
        != summary["evaluation_sha256"]
    ):
        raise RuntimeError(
            "Evaluation dataset SHA256 mismatch"
        )

    # Verify the raw input used by preparation.

    raw_provenance = validate_raw_input_provenance(
        sm=sm,
        s3=s3,
        steps=steps,
        technology=technology,
        expected_sha256=summary["input_sha256"],
    )

    # Verify the actual SageMaker training input.

    verified_training_uri = validate_training_input(
        sm=sm,
        training_job_name=training_job_name,
        expected_train_uri=train_uri,
    )

    return {
        "technology": technology.upper(),

        "verification_status": "verified",

        "raw_input_s3_uri": raw_provenance[
            "raw_input_s3_uri"
        ],

        "summary_s3_uri": summary_uri,

        "train_s3_uri": verified_training_uri,

        "evaluation_s3_uri": evaluation_uri,

        "input_sha256": raw_provenance[
            "input_sha256"
        ],

        "train_sha256": actual_train_sha256,

        "evaluation_sha256": (
            actual_evaluation_sha256
        ),

        "split_method": summary.get(
            "split_method"
        ),

        "train_rows": summary.get(
            "train_rows"
        ),

        "evaluation_rows": summary.get(
            "evaluation_rows"
        ),

        "training_job": training_job_name,
    }
