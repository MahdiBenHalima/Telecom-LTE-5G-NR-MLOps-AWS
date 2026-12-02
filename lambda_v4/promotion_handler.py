"""Publish completed comparison records and consume them for isolated promotion."""

import hashlib
import json
import logging
import math
import os
import re
import time
import uuid

import boto3
from botocore.exceptions import ClientError

from src.sagemaker.simulation_promotion import TEST_BUCKET, apply_comparison, passes_thresholds, read

SOURCE = "radio-mlops.comparison-test"
EVENT_TYPE = "Simulation Comparison Recorded"
PREFIX = "simulation-holdout#"
FIXTURE_PREFIX = "simulation-holdout-fixture#"
LOGGER = logging.getLogger()
LOGGER.setLevel(logging.INFO)


def publish(records, events, table):
    for record in records:
        key = record["dynamodb"]["Keys"]["batch_id"]["S"]
        if record["eventName"] != "INSERT" or not key.startswith((PREFIX, FIXTURE_PREFIX)):
            continue
        response = events.put_events(Entries=[{
            "Source": SOURCE, "DetailType": EVENT_TYPE, "Detail": json.dumps({"key": key, "table": table}),
        }])
        if response["FailedEntryCount"]:
            raise RuntimeError("EventBridge rejected comparison notification")


def register_candidate(s3, sm, tech, arn, result):
    candidate = result["models"]["challenger"]
    run = arn.rsplit("/", 1)[-1]
    if run != candidate["execution"]:
        raise ValueError("Candidate lineage differs from the comparison")
    steps = (
        step for page in sm.get_paginator("list_pipeline_execution_steps").paginate(PipelineExecutionArn=arn)
        for step in page["PipelineExecutionSteps"]
    )
    step = next(step for step in steps if step["StepName"] == f"Train{tech.upper()}")
    job = step["Metadata"]["TrainingJob"]["Arn"].rsplit("/", 1)[-1]
    description = sm.describe_training_job(TrainingJobName=job)
    uri = description["ModelArtifacts"]["S3ModelArtifacts"]
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    with s3.get_object(Bucket=bucket, Key=key)["Body"] as body:
        artifact = body.read()
    if hashlib.sha256(artifact).hexdigest() != candidate["sha256"]:
        raise ValueError("Candidate SHA-256 differs from the comparison")

    # Use an execution-ID-derived version so retried registration selects the same keys.
    champion_version = result["models"]["champion"]["version"]
    if not re.fullmatch(r"v[1-9][0-9]*", champion_version):
        raise ValueError("Invalid champion version")
    version = f"v{int(champion_version[1:]) + 1 + int(hashlib.sha256(run.encode()).hexdigest()[:16], 16)}"
    prefix = f"model-registry/{tech}/versions/{version}"
    metadata = json.dumps({
        "technology": tech.upper(), "version": version, "status": "candidate",
        "operational_scope": "isolated_test", "sha256": candidate["sha256"],
        "pipeline_execution_id": run,
    }, sort_keys=True).encode()

    for name, payload in (("model.tar.gz", artifact), ("metadata.json", metadata)):
        object_key = f"{prefix}/{name}"
        try:
            s3.put_object(Bucket=TEST_BUCKET, Key=object_key, Body=payload, IfNoneMatch="*")
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in {"PreconditionFailed", "412"}:
                raise
            if read(s3, object_key)[0] != payload:
                raise ValueError("Candidate version exists with different content") from exc
    return {**result, "models": {**result["models"], "challenger": {**candidate, "version": version}}}


def check_api(tech, expected, inject_failure=False):
    if os.environ.get("MODEL_BUCKET") != TEST_BUCKET:
        raise RuntimeError("FastAPI smoke test must use the isolated registry")
    from fastapi.testclient import TestClient
    from src.api.main import app
    from src.inference import get_selected_features

    async def smoke_app(scope, receive, send):
        if inject_failure and scope["type"] == "http" and scope["path"] == "/health":
            await send({"type": "http.response.start", "status": 503, "headers": []})
            await send({"type": "http.response.body", "body": b"Injected test failure"})
            return
        await app(scope, receive, send)

    time.sleep(1.1)
    with TestClient(smoke_app) as client:
        health = client.get("/health")
        if health.status_code != 200 or health.json().get("status") != "ok":
            raise RuntimeError(f"FastAPI health returned HTTP {health.status_code}")
        loaded = client.get("/models/status").json()["models"][tech.upper()]
        if loaded["version"] != expected["version"] or loaded["sha256"] != expected["sha256"]:
            raise RuntimeError("FastAPI loaded an unexpected artifact")
        payload = {
            "technology": tech.upper(), "base_station": "Promotion smoke test",
            "sector": "1", "timestamp": "2026-11-27T19:00:00Z",
            "features": dict.fromkeys(get_selected_features(tech.upper()), 10.0),
        }
        response = client.post("/predict", json=payload)
        response.raise_for_status()
        prediction = response.json()
        if prediction["model_version"] != expected["version"] or not math.isfinite(
            prediction["predicted_rb_utilization"]
        ):
            raise RuntimeError("FastAPI prediction verification failed")


def consume(event, ddb, s3, sm, table):
    key = event.get("detail", {}).get("key", "")
    if event.get("source") != SOURCE or event.get("detail-type") != EVENT_TYPE or not key.startswith((PREFIX, FIXTURE_PREFIX)):
        return {"status": "IGNORED"}
    if event["detail"].get("table", table) != table:
        return {"status": "IGNORED"}
    item = ddb.get_item(
        TableName=table, Key={"batch_id": {"S": key}}, ConsistentRead=True,
    ).get("Item")
    if not item:
        raise ValueError("Comparison record not found")
    report = json.loads(item["report_json"]["S"])
    arn = report["execution_arn"]
    fixture = key.startswith(FIXTURE_PREFIX)
    if key != (FIXTURE_PREFIX if fixture else PREFIX) + arn or not re.fullmatch(
        r"arn:aws:sagemaker:us-east-1:[0-9]{12}:pipeline/RadioLTEAndNRSimulationPipeline/execution/[a-z0-9]+",
        arn,
    ):
        raise ValueError("Unexpected simulation comparison key")
    if fixture and report.get("fixture") != "promotion_smoke_test":
        raise ValueError("Invalid promotion test fixture")
    namespace = "simulation-promotion-fixture" if fixture else "simulation-promotion"
    results = {}
    for tech, comparison in report["results"].items():
        if tech not in {"lte", "nr"}:
            raise ValueError("Unknown technology in comparison")
        result_key = {"batch_id": {"S": f"{namespace}#{arn}#{tech}"}}
        owner = uuid.uuid4().hex
        now = int(time.time())
        try:
            claim = ddb.update_item(
                TableName=table, Key=result_key, ReturnValues="ALL_NEW",
                UpdateExpression="SET #status = :processing, #owner = :owner, lease_until = :until",
                ConditionExpression=(
                    "attribute_not_exists(batch_id) OR "
                    "(#status = :processing AND lease_until <= :now)"
                ),
                ExpressionAttributeNames={"#status": "status", "#owner": "owner"},
                ExpressionAttributeValues={
                    ":processing": {"S": "PROCESSING"}, ":owner": {"S": owner},
                    ":until": {"N": str(now + 140)}, ":now": {"N": str(now)},
                },
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            current = ddb.get_item(TableName=table, Key=result_key, ConsistentRead=True)["Item"]
            if current["status"]["S"] == "PROCESSING":
                raise RuntimeError("Promotion lease held; retry after expiration") from exc
            results[tech] = "DUPLICATE"
            continue
        try:
            if passes_thresholds(comparison):
                comparison = register_candidate(s3, sm, tech, arn, comparison)

                def verify(technology, expected):
                    failed = (fixture and technology == "nr"
                              and expected["version"] == comparison["models"]["challenger"]["version"])
                    check_api(technology, expected, inject_failure=failed)

                def persist_rollback(intent):
                    ddb.update_item(
                        TableName=table, Key=result_key,
                        UpdateExpression="SET rollback_intent = :intent",
                        ConditionExpression="#owner = :owner",
                        ExpressionAttributeNames={"#owner": "owner"},
                        ExpressionAttributeValues={
                            ":owner": {"S": owner}, ":intent": {"S": json.dumps(intent)},
                        },
                    )

                saved_intent = claim["Attributes"].get("rollback_intent")
                decision = apply_comparison(
                    s3, tech, comparison, verify, operation_id=result_key["batch_id"]["S"],
                    rollback_intent=json.loads(saved_intent["S"]) if saved_intent else None,
                    save_rollback_intent=persist_rollback,
                )
            else:
                decision = {"status": "KEEP_CHAMPION"}
        except Exception:
            LOGGER.exception("Promotion unfinished for %s", result_key["batch_id"]["S"])
            raise
        ddb.put_item(
            TableName=table, Item={**result_key, "status": {"S": decision["status"]},
                                   "result_json": {"S": json.dumps(decision)}},
            ConditionExpression="#owner = :owner",
            ExpressionAttributeNames={"#owner": "owner"},
            ExpressionAttributeValues={":owner": {"S": owner}},
        )
        results[tech] = decision["status"]
    return {"status": "PROCESSED", "results": results}


def lambda_handler(event, context):
    if "Records" in event:
        publish(event["Records"], boto3.client("events"), os.environ["DDB_TABLE"])
        return {"status": "PUBLISHED"}
    result = consume(event, boto3.client("dynamodb"), boto3.client("s3"), boto3.client("sagemaker"),
                     os.environ["DDB_TABLE"])
    LOGGER.info("promotion_result=%s", json.dumps(result))
    return result
