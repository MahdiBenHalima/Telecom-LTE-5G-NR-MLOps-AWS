"""Exercise automatic promotion and guarded rollback in the simulation registry."""

import hashlib
import json
import math
import os
import re

from botocore.exceptions import ClientError

TEST_BUCKET = os.getenv("SIMULATION_REGISTRY_BUCKET", "radio-mlops-sim-test-example")
if not re.fullmatch(r"radio-mlops-sim-test-[a-z0-9-]+", TEST_BUCKET):
    raise ValueError("SIMULATION_REGISTRY_BUCKET must be a dedicated simulation bucket")


def read(s3, key):
    response = s3.get_object(Bucket=TEST_BUCKET, Key=key)
    with response["Body"] as body:
        return body.read(), response["ETag"]


def passes_thresholds(result):
    models = result["models"]
    old, new = (models[role]["metrics"] for role in ("champion", "challenger"))
    values = (old["mae"], new["mae"], old["rmse"], new["rmse"], result["retained_fraction"])
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Invalid comparison metrics")
    return (
        0.95 <= result["retained_fraction"] <= 1
        and old["mae"] > 0
        and (old["mae"] - new["mae"]) / old["mae"] >= 0.01
        and new["rmse"] <= old["rmse"]
    )


def apply_comparison(s3, technology, result, check_api, *, operation_id=None, checkpoint=None, rollback_intent=None, save_rollback_intent=None):
    if technology not in {"lte", "nr"}:
        raise ValueError("Invalid technology")
    if not passes_thresholds(result):
        return {"status": "KEEP_CHAMPION"}

    models = result["models"]
    champion, challenger = models["champion"], models["challenger"]
    versions = (champion["version"], challenger["version"])
    if any(not isinstance(v, str) or not re.fullmatch(r"v[1-9][0-9]*", v) for v in versions):
        raise ValueError("Promotion requires registered model versions")
    if int(versions[1][1:]) <= int(versions[0][1:]):
        raise ValueError("The challenger must have a newer version")
    if champion["sha256"] == challenger["sha256"]:
        raise ValueError("The challenger must be a distinct model")

    root = f"model-registry/{technology}"
    key = f"{root}/champion.json"
    active_raw, active_etag = read(s3, key)
    active = json.loads(active_raw)
    if rollback_intent and hashlib.sha256(active_raw).hexdigest() == rollback_intent["previous_sha256"]:
        check_api(technology, champion)
        return {"status": "ROLLED_BACK", "restored_version": champion["version"],
                "cause": rollback_intent["cause"]}

    resuming = (
        operation_id is not None
        and active["version"] == challenger["version"]
        and active.get("promotion_operation_id") == operation_id
    )
    if rollback_intent and not resuming:
        raise RuntimeError("Champion changed while rollback was pending")
    if resuming:
        previous_raw = active["promotion_previous_pointer"].encode()
    else:
        previous_raw = active_raw
    previous = json.loads(previous_raw)
    if previous["version"] != champion["version"] or previous["technology"] != technology.upper():
        raise ValueError("The active champion has changed")
    for model in (champion, challenger):
        prefix = f"{root}/versions/{model['version']}"
        metadata = json.loads(read(s3, f"{prefix}/metadata.json")[0])
        artifact = read(s3, f"{prefix}/model.tar.gz")[0]
        if (
            metadata["technology"] != technology.upper()
            or metadata["version"] != model["version"]
            or metadata.get("operational_scope") != "isolated_test"
            or metadata["sha256"] != model["sha256"]
            or metadata["pipeline_execution_id"] != model["execution"]
            or hashlib.sha256(artifact).hexdigest() != model["sha256"]
        ):
            raise ValueError(f"Registry evidence mismatch for {technology}/{model['version']}")

    candidate = f"{root}/versions/{challenger['version']}"
    pointer = {
        **previous, "version": challenger["version"], "previous_version": champion["version"],
        "model_s3_uri": f"s3://{TEST_BUCKET}/{candidate}/model.tar.gz",
        "metadata_s3_uri": f"s3://{TEST_BUCKET}/{candidate}/metadata.json",
        "promotion_type": "automatic_isolated_test", "promotion_execution": challenger["execution"],
    }
    if operation_id is not None:
        pointer.update(promotion_operation_id=operation_id,
                       promotion_previous_pointer=previous_raw.decode())
    if resuming:
        promoted_etag = active_etag
    else:
        promoted = s3.put_object(
            Bucket=TEST_BUCKET, Key=key, Body=json.dumps(pointer).encode(),
            ContentType="application/json", IfMatch=active_etag,
        )
        promoted_etag = promoted["ETag"]
        if checkpoint is not None:
            checkpoint()
    if rollback_intent is None:
        try:
            check_api(technology, challenger)
        except Exception as exc:
            rollback_intent = {"previous_sha256": hashlib.sha256(previous_raw).hexdigest(),
                               "cause": str(exc)}
            if save_rollback_intent is not None:
                save_rollback_intent(rollback_intent)
        else:
            return {"status": "PROMOTED", "version": challenger["version"]}

    if hashlib.sha256(previous_raw).hexdigest() != rollback_intent["previous_sha256"]:
        raise RuntimeError("Rollback checkpoint does not match the previous pointer")
    try:
        s3.put_object(
            Bucket=TEST_BUCKET, Key=key, Body=previous_raw,
            ContentType="application/json", IfMatch=promoted_etag,
        )
    except ClientError as restore_error:
        raise RuntimeError("Rollback write failed; verify the active pointer") from restore_error
    check_api(technology, champion)
    return {"status": "ROLLED_BACK", "restored_version": champion["version"],
            "cause": rollback_intent["cause"]}
