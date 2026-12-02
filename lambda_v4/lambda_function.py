import json
import logging
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

import validate_incoming_batch as validator
import simulation_workflow as simulation


LOG = logging.getLogger()
LOG.setLevel(logging.INFO)

REGION = os.getenv("AWS_REGION", "us-east-1")
TABLE = os.getenv("DDB_TABLE", "RadioMLOps-RetrainingBatches")
DRY_RUN = os.getenv("DRY_RUN", "true").lower() != "false"

if not DRY_RUN and os.getenv("SIMULATION_DATA_BUCKET"):
    bucket = os.environ["SIMULATION_DATA_BUCKET"]
    if not re.fullmatch(r"radio-mlops-sim-test-[a-z0-9-]+", bucket):
        raise ValueError("SIMULATION_DATA_BUCKET must be a dedicated simulation bucket")
    validator.BUCKET = bucket


ALLOWED_ALARMS = {
    value.strip()
    for value in os.getenv(
        "ALLOWED_ALARMS",
        "RadioMLOps-NR-High-MAE",
    ).split(",")
    if value.strip()
}

ddb = boto3.client("dynamodb", region_name=REGION)


def respond(status, **fields):
    result = {"status": status, **fields}
    LOG.info(json.dumps(result, default=str))
    return result


def lambda_handler(event, context):
    if not isinstance(event, dict):
        return respond("IGNORED", reason="Invalid event")

    detail = event.get("detail")
    if not isinstance(detail, dict):
        return respond("IGNORED", reason="Invalid event detail")

    if not DRY_RUN:
        return handle_simulation(event, detail)

    state = detail.get("state")
    if not isinstance(state, dict):
        return respond("IGNORED", reason="Invalid alarm state")

    alarm = detail.get("alarmName")

    if (
        event.get("source") != "aws.cloudwatch"
        or event.get("detail-type") != "CloudWatch Alarm State Change"
        or alarm not in ALLOWED_ALARMS
        or state.get("value") != "ALARM"
    ):
        return respond("IGNORED", reason="Alarm event not allowed")

    # Éviter une divergence entre configuration Lambda et validateur.
    configured_bucket = os.getenv("DATA_BUCKET", validator.BUCKET)

    if configured_bucket != validator.BUCKET:
        return respond(
            "CONFIG_REQUIRED",
            reason="DATA_BUCKET differs from validator bucket",
        )

    manifest_key = os.getenv("MANIFEST_KEY", "").strip()
    match = re.fullmatch(
        r"datasets/incoming/(batch-[A-Za-z0-9_-]{8,60})/manifest\.json",
        manifest_key,
    )

    if not match:
        return respond(
            "CONFIG_REQUIRED",
            reason="Valid MANIFEST_KEY required",
        )

    batch_id = match.group(1)

    # Espace distinct des anciennes réservations temporaires V3.
    claim_id = f"validation-v4#{batch_id}"
    token = getattr(context, "aws_request_id", None) or str(uuid.uuid4())
    claimed_at = datetime.now(timezone.utc).isoformat()

    claim = {
        "batch_id": {"S": claim_id},
        "source_batch": {"S": batch_id},
        "claim_token": {"S": token},
        "status": {"S": "VALIDATING"},
        "claimed_at": {"S": claimed_at},
        "mode": {"S": "DRY_RUN"},
        "manifest_key": {"S": manifest_key},
    }

    try:
        ddb.put_item(
            TableName=TABLE,
            Item=claim,
            ConditionExpression="attribute_not_exists(batch_id)",
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")

        if code == "ConditionalCheckFailedException":
            return respond(
                "DUPLICATE",
                batch_id=batch_id,
                reason="V4 validation claim already exists",
            )

        # Lever l'erreur permet à AWS de signaler l'échec d'exécution.
        LOG.exception("Unable to reserve validation batch")
        raise

    try:
        # Chaque invocation utilise un dossier temporaire indépendant.
        with tempfile.TemporaryDirectory(
            prefix="radio-validation-",
            dir="/tmp",
        ) as directory:
            report = validator.validate_batch(
                batch_id=batch_id,
                workdir=Path(directory),
            )

        policy = report["training_policy"]

        simulation_passed = (
            report["valid"] is True
            and report["training_eligible"] is True
            and policy["simulation_validation_passed"] is True
        )

        # Cette première intégration accepte uniquement la simulation.
        status = (
            "VALIDATED_DRY_RUN"
            if simulation_passed
            else "BLOCKED"
        )

        result = {
            "batch_id": batch_id,
            "alarm_name": alarm,
            "integrity_valid": report["integrity_valid"],
            "valid": report["valid"],
            "training_eligible": report["training_eligible"],
            "training_policy": policy,
            "automatic_training_authorized": False,
            "sagemaker_started": False,
            "datasets": {
                tech: {
                    "rows": dataset["rows"],
                    "sha256": dataset["sha256"],
                    "errors": dataset["errors"],
                    "warnings": dataset["warnings"],
                    "freshness": dataset["freshness"],
                }
                for tech, dataset in report["datasets"].items()
            },
        }

    except Exception:
        # Conserver VALIDATING en cas d'erreur technique.
        # Une reprise doit alors être examinée explicitement.
        LOG.exception(
            "Validation failed; claim retained for batch %s",
            batch_id,
        )
        raise

    completed_item = {
        **claim,
        "status": {"S": status},
        "completed_at": {
            "S": datetime.now(timezone.utc).isoformat()
        },
        "result_json": {
            "S": json.dumps(result, allow_nan=False)
        },
    }

    # Remplacer uniquement notre propre réservation.
    ddb.put_item(
        TableName=TABLE,
        Item=completed_item,
        ConditionExpression=(
            "claim_token = :token AND #status = :validating"
        ),
        ExpressionAttributeNames={
            "#status": "status",
        },
        ExpressionAttributeValues={
            ":token": {"S": token},
            ":validating": {"S": "VALIDATING"},
        },
    )

    return respond(status, **result)


def handle_simulation(event, detail):
    version = os.getenv("SIMULATION_PIPELINE_VERSION", "")
    if not re.fullmatch(r"[1-9][0-9]*", version):
        return respond("CONFIG_REQUIRED", reason="Set SIMULATION_PIPELINE_VERSION")

    source = event.get("source")
    event_type = event.get("detail-type")
    if source == "aws.sagemaker" and event_type == "SageMaker Model Building Pipeline Execution Status Change":
        return respond(**simulation.record_terminal(
            detail, TABLE, ddb, boto3.client("sagemaker", region_name=REGION),
        ))

    if source != "aws.s3" or event_type != "Object Created":
        return respond("IGNORED", reason="Expected an incoming simulation manifest")
    bucket = detail.get("bucket")
    obj = detail.get("object")
    if not isinstance(bucket, dict) or not isinstance(obj, dict):
        return respond("IGNORED", reason="Invalid S3 event")
    key = obj.get("key")
    match = simulation.MANIFEST.fullmatch(key) if isinstance(key, str) else None
    if not match or bucket.get("name") != validator.BUCKET:
        return respond("IGNORED", reason="Manifest source not allowed")

    with tempfile.TemporaryDirectory(prefix="radio-simulation-") as directory:
        return respond(**simulation.launch(
            match.group(1), int(version), TABLE, ddb,
            boto3.client("sagemaker", region_name=REGION), validator,
            Path(directory), validator.create_s3_client,
        ))
