
import argparse
import hashlib
import io
import json
import os
import re
import tarfile
import uuid

from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import boto3
import joblib

from botocore.exceptions import ClientError


# ============================================================
# 1. CONFIGURATION
# ============================================================

BUCKET = os.environ["MODEL_BUCKET"]

REGION = os.getenv(
    "AWS_REGION",
    "us-east-1",
)

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "data" / "rollback_reports"

VERSION_PATTERN = re.compile(r"^v[0-9]+$")


# ============================================================
# 2. UTILITIES
# ============================================================

def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def validate_technology(value):
    technology = str(value).lower()

    if technology not in ("lte", "nr"):
        raise ValueError(
            f"Unsupported technology: {value}"
        )

    return technology


def validate_version(value):
    if (
        not isinstance(value, str)
        or not VERSION_PATTERN.fullmatch(value)
    ):
        raise ValueError(
            f"Invalid version: {value}"
        )

    return value


def get_s3_client():
    return boto3.client(
        "s3",
        region_name=REGION,
    )


def champion_key(technology):
    return (
        f"model-registry/"
        f"{technology}/champion.json"
    )


def model_key(technology, version):
    return (
        f"model-registry/{technology}/"
        f"versions/{version}/model.tar.gz"
    )


def metadata_key(technology, version):
    return (
        f"model-registry/{technology}/"
        f"versions/{version}/metadata.json"
    )


# ============================================================
# 3. READ S3 DOCUMENTS
# ============================================================

def read_s3_json(s3, key):
    response = s3.get_object(
        Bucket=BUCKET,
        Key=key,
    )

    return json.loads(
        response["Body"].read()
    )


def read_champion(s3, technology):
    champion = read_s3_json(
        s3,
        champion_key(technology),
    )

    if not isinstance(champion, dict):
        raise ValueError(
            "Invalid Champion pointer"
        )

    if (
        str(
            champion.get("technology", "")
        ).lower()
        != technology
    ):
        raise ValueError(
            "Champion technology mismatch"
        )

    validate_version(
        champion.get("version")
    )

    return champion


def read_champion_with_etag(s3, technology):
    """
    Read Champion content and ETag
    from the same S3 response.
    """

    response = s3.get_object(
        Bucket=BUCKET,
        Key=champion_key(technology),
    )

    champion = json.loads(
        response["Body"].read()
    )

    if not isinstance(champion, dict):
        raise ValueError(
            "Invalid Champion pointer"
        )

    if (
        str(
            champion.get("technology", "")
        ).lower()
        != technology
    ):
        raise ValueError(
            "Champion technology mismatch"
        )

    validate_version(
        champion.get("version")
    )

    etag = response.get("ETag")

    if not etag:
        raise ValueError(
            "Champion ETag missing"
        )

    return champion, etag


# ============================================================
# 4. VERIFY TARGET MODEL
# ============================================================

def verify_target_model(
    s3,
    technology,
    version,
):
    """
    Verify target model artifact and
    feature compatibility.

    No S3 modification.
    """

    from src.api.champion_loader import (
        validate_model_features,
    )

    key = model_key(
        technology,
        version,
    )

    response = s3.get_object(
        Bucket=BUCKET,
        Key=key,
    )

    archive_bytes = response["Body"].read()

    sha256 = hashlib.sha256(
        archive_bytes
    ).hexdigest()

    with tarfile.open(
        fileobj=io.BytesIO(archive_bytes),
        mode="r:gz",
    ) as archive:

        candidates = [
            member
            for member in archive.getmembers()
            if (
                member.isfile()
                and member.name.endswith(
                    (".joblib", ".pkl")
                )
            )
        ]

        if len(candidates) != 1:
            raise ValueError(
                "Expected exactly one model file"
            )

        member = candidates[0]

        path = PurePosixPath(
            member.name
        )

        if (
            path.is_absolute()
            or ".." in path.parts
        ):
            raise ValueError(
                "Unsafe model archive"
            )

        source = archive.extractfile(
            member
        )

        if source is None:
            raise ValueError(
                "Cannot extract target model"
            )

        with source:
            model_bytes = source.read()

    # Deserialize only trusted artifacts
    # from the controlled model registry.

    model = joblib.load(
        io.BytesIO(model_bytes)
    )

    if not callable(
        getattr(model, "predict", None)
    ):
        raise ValueError(
            "Target model cannot predict"
        )

    validate_model_features(
        technology,
        model,
    )

    return {
        "model_key": key,
        "sha256": sha256,
        "features_validated": True,
    }


# ============================================================
# 5. SAVE LOCAL AUDIT REPORT
# ============================================================

def save_report(report):
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    technology = report[
        "technology"
    ].lower()

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    operation_id = report["operation_id"]

    path = REPORT_DIR / (
        f"{technology}_rollback_"
        f"{timestamp}_{operation_id}.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return path


# ============================================================
# 6. ROLLBACK CONTROLLER
# ============================================================

def rollback(
    technology,
    target_version,
    expected_current_version,
    execute=False,
    approval=False,
):
    technology = validate_technology(
        technology
    )

    target_version = validate_version(
        target_version
    )

    expected_current_version = validate_version(
        expected_current_version
    )

    # Reject execution without approval
    # before performing any write.

    if execute and not approval:
        raise PermissionError(
            "Execution requires --approve"
        )

    s3 = get_s3_client()

    current = read_champion(
        s3,
        technology,
    )

    current_version = current["version"]

    # --------------------------------------------------------
    # Validate current Champion
    # --------------------------------------------------------

    if current_version != expected_current_version:
        raise ValueError(
            "Current Champion version mismatch. "
            f"Expected {expected_current_version}, "
            f"found {current_version}"
        )

    if current_version == target_version:
        raise ValueError(
            "Target is already the Champion"
        )

    if (
        int(target_version[1:])
        >= int(current_version[1:])
    ):
        raise ValueError(
            "Rollback target must be older "
            "than current Champion"
        )

    # --------------------------------------------------------
    # Verify rollback target
    # --------------------------------------------------------

    target = verify_target_model(
        s3,
        technology,
        target_version,
    )

    metadata = read_s3_json(
        s3,
        metadata_key(
            technology,
            target_version,
        ),
    )

    if not isinstance(metadata, dict):
        raise ValueError(
            "Invalid target model metadata"
        )

    if (
        metadata.get("version") != target_version
        or metadata.get("technology") != technology.upper()
        or metadata.get("sha256") != target["sha256"]
    ):
        raise ValueError("Rollback target metadata does not match the model")

    operation_id = uuid.uuid4().hex[:12]

    report = {
        "operation_id": operation_id,
        "timestamp": utc_now(),
        "technology": technology.upper(),
        "bucket": BUCKET,
        "current_version": current_version,
        "target_version": target_version,
        "target_model": target,
        "target_metadata_exists": True,
        "mode": (
            "EXECUTE"
            if execute
            else "DRY_RUN"
        ),
        "status": "VALIDATED",
        "rollback_executed": False,
    }

    # --------------------------------------------------------
    # DRY RUN
    # --------------------------------------------------------

    if not execute:
        report["status"] = "DRY_RUN_OK"

        path = save_report(report)

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        print("Report:", path)

        return report

    # --------------------------------------------------------
    # READ CHAMPION + ETAG
    # --------------------------------------------------------

    latest, etag = read_champion_with_etag(
        s3,
        technology,
    )

    if latest["version"] != expected_current_version:
        raise RuntimeError(
            "Champion changed during validation"
        )

    # --------------------------------------------------------
    # PREPARE NEW POINTER
    # --------------------------------------------------------

    new_pointer = dict(latest)

    new_pointer["version"] = target_version
    new_pointer["previous_version"] = current_version
    new_pointer["model_s3_uri"] = f"s3://{BUCKET}/{model_key(technology, target_version)}"
    new_pointer["metadata_s3_uri"] = f"s3://{BUCKET}/{metadata_key(technology, target_version)}"
    new_pointer["rollback_timestamp"] = utc_now()
    new_pointer["rollback_reason"] = (
        "Controlled manual rollback"
    )
    new_pointer["rollback_operation_id"] = (
        operation_id
    )

    # --------------------------------------------------------
    # CONDITIONAL S3 WRITE
    # --------------------------------------------------------

    try:
        s3.put_object(
            Bucket=BUCKET,
            Key=champion_key(technology),
            Body=json.dumps(
                new_pointer,
                indent=2,
            ).encode("utf-8"),
            ContentType="application/json",
            IfMatch=etag,
        )

    except ClientError as exc:
        error = exc.response.get(
            "Error",
            {},
        )

        code = error.get(
            "Code",
            "",
        )

        if code in (
            "PreconditionFailed",
            "ConditionalRequestConflict",
            "412",
            "409",
        ):
            report["status"] = (
                "CONCURRENT_MODIFICATION"
            )

            path = save_report(report)

            print("Report:", path)

            raise RuntimeError(
                "Rollback aborted: Champion "
                "was modified concurrently"
            ) from exc

        raise

    # --------------------------------------------------------
    # VERIFY S3 POINTER AFTER WRITE
    # --------------------------------------------------------

    try:
        confirmed = read_champion(
            s3,
            technology,
        )

        if (
            confirmed.get("version")
            != target_version
            or confirmed.get(
                "rollback_operation_id"
            )
            != operation_id
        ):
            raise RuntimeError(
                "Rollback pointer verification failed"
            )

    except Exception:
        report["status"] = (
            "POST_WRITE_VERIFICATION_FAILED"
        )

        # The S3 write may have succeeded.
        # Do not automatically retry.

        path = save_report(report)

        print("Report:", path)

        raise

    # --------------------------------------------------------
    # SUCCESS
    # --------------------------------------------------------

    report["status"] = "ROLLBACK_EXECUTED"
    report["rollback_executed"] = True
    report["completed_at"] = utc_now()

    path = save_report(report)

    print(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("Report:", path)

    return report


# ============================================================
# 7. COMMAND LINE INTERFACE
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Controlled Champion rollback"
        )
    )

    parser.add_argument(
        "--technology",
        required=True,
        choices=["lte", "nr"],
    )

    parser.add_argument(
        "--target-version",
        required=True,
    )

    parser.add_argument(
        "--expected-current-version",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    parser.add_argument(
        "--approve",
        action="store_true",
    )

    args = parser.parse_args()

    rollback(
        technology=args.technology,
        target_version=args.target_version,
        expected_current_version=(
            args.expected_current_version
        ),
        execute=args.execute,
        approval=args.approve,
    )


if __name__ == "__main__":
    main()
