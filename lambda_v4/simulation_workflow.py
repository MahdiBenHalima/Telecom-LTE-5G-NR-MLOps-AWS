"""Simulation-only launch and terminal-state tracking for the validation Lambda."""

import base64
import hashlib
import json
import re
from pathlib import Path

from botocore.exceptions import ClientError


PIPELINE = "RadioLTEAndNRSimulationPipeline"
MANIFEST = re.compile(r"datasets/incoming/(batch-[A-Za-z0-9_-]{8,60})/manifest\.json")
TERMINAL = {"Succeeded", "Failed", "Stopped", "CompletedWithFailures"}


def conditional_failure(exc):
    return exc.response["Error"]["Code"] == "ConditionalCheckFailedException"


def snapshot(s3, bucket, batch, tech, directory, digest):
    key = f"datasets/validated-simulation/{batch}/{digest}/{tech}_radio_clean.csv"
    checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
    try:
        with (Path(directory) / f"{tech}_radio_clean.csv").open("rb") as body:
            s3.put_object(
                Bucket=bucket, Key=key, Body=body, IfNoneMatch="*",
                ChecksumSHA256=checksum,
            )
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in {"PreconditionFailed", "412"}:
            raise
        existing = s3.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        if existing.get("ChecksumSHA256") != checksum:
            raise ValueError(f"Snapshot checksum mismatch for {tech}") from exc
    return f"s3://{bucket}/{key}"


def launch(batch, version, table, ddb, sm, validator, directory, s3_factory):
    key = {"batch_id": {"S": f"simulation-launch#{batch}"}}

    def load():
        return ddb.get_item(TableName=table, Key=key, ConsistentRead=True).get("Item")

    item = load()
    recovering = item is not None
    if item is None:
        report = validator.validate_batch(batch_id=batch, workdir=directory)
        policy = report["training_policy"]
        if not (
            report["integrity_valid"] is True
            and report["valid"] is True
            and report["training_eligible"] is True
            and policy["simulation_validation_passed"] is True
            and report["automatic_training_authorized"] is False
        ):
            return {"status": "BLOCKED", "batch_id": batch}

        s3 = s3_factory()
        params = {"SplitMode": "dynamic", "TrainRatio": "0.8", "ModelVariant": "challenger"}
        for tech, parameter in (("lte", "InputLTE"), ("nr", "InputNR")):
            params[parameter] = snapshot(
                s3, validator.BUCKET, batch, tech, directory, report["datasets"][tech]["sha256"],
            )
        plan = json.dumps({"version": version, "parameters": params}, sort_keys=True)
        token = hashlib.sha256(f"{PIPELINE}:{batch}:{plan}".encode()).hexdigest()
        item = {
            **key, "status": {"S": "START_PENDING"}, "request_token": {"S": token},
            "plan": {"S": plan}, "source_batch": {"S": batch},
        }
        try:
            ddb.put_item(TableName=table, Item=item, ConditionExpression="attribute_not_exists(batch_id)")
        except ClientError as exc:
            if not conditional_failure(exc):
                raise
            item = load()
            recovering = True
            if item is None:
                raise

    status = item["status"]["S"]
    if status != "START_PENDING":
        return {"status": "DUPLICATE", "batch_id": batch, "batch_status": status}

    plan = json.loads(item["plan"]["S"])
    token = item["request_token"]["S"]
    arn = recover_execution(sm, batch, plan, token) if recovering else None
    if arn is None:
        result = sm.start_pipeline_execution(
            PipelineName=PIPELINE, PipelineVersionId=plan["version"],
            PipelineParameters=[
                {"Name": name, "Value": value} for name, value in plan["parameters"].items()
            ],
            ClientRequestToken=token, PipelineExecutionDisplayName=f"sim-{token[:20]}",
            PipelineExecutionDescription=f"radio-mlops-simulation:{batch}",
            ParallelismConfiguration={"MaxParallelExecutionSteps": 1},
        )
        arn = result["PipelineExecutionArn"]
    try:
        ddb.update_item(
            TableName=table, Key=key,
            UpdateExpression="SET #status = :started, execution_arn = :arn",
            ConditionExpression="#status = :pending AND request_token = :token",
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={
                ":started": {"S": "STARTED"}, ":pending": {"S": "START_PENDING"},
                ":arn": {"S": arn}, ":token": {"S": token},
            },
        )
    except ClientError as exc:
        if not conditional_failure(exc):
            raise
    return {"status": "STARTED", "batch_id": batch, "execution_arn": arn}



def recover_execution(sm, batch, plan, token):
    display = f"sim-{token[:20]}"
    description = f"radio-mlops-simulation:{batch}"
    executions = sm.get_paginator("list_pipeline_executions").paginate(PipelineName=PIPELINE)
    matches = [
        entry["PipelineExecutionArn"]
        for page in executions
        for entry in page.get("PipelineExecutionSummaries", [])
        if entry.get("PipelineExecutionDisplayName") == display
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError("Multiple SageMaker executions match the reserved launch")
    arn = matches[0]
    actual = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
    parameters = {
        value["Name"]: value["Value"]
        for page in sm.get_paginator("list_pipeline_parameters_for_execution").paginate(PipelineExecutionArn=arn)
        for value in page.get("PipelineParameters", [])
    }
    if (
        actual.get("PipelineExecutionDescription") != description
        or actual.get("PipelineVersionId") != plan["version"]
        or any(parameters.get(name) != value for name, value in plan["parameters"].items())
    ):
        raise RuntimeError("Recovered SageMaker execution does not match the reserved launch")
    return arn

def record_terminal(detail, table, ddb, sm):
    arn = detail.get("pipelineExecutionArn", "")
    state = detail.get("currentPipelineExecutionStatus")
    if not isinstance(arn, str) or f":pipeline/{PIPELINE}/execution/" not in arn or state not in TERMINAL:
        return {"status": "IGNORED"}

    execution = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
    description = execution.get("PipelineExecutionDescription", "")
    match = re.fullmatch(r"radio-mlops-simulation:(batch-[A-Za-z0-9_-]{8,60})", description)
    if not match or execution["PipelineExecutionStatus"] != state:
        return {"status": "IGNORED"}
    batch = match.group(1)
    key = {"batch_id": {"S": f"simulation-launch#{batch}"}}
    item = ddb.get_item(TableName=table, Key=key, ConsistentRead=True).get("Item")
    if not item:
        return {"status": "IGNORED"}
    if execution.get("PipelineExecutionDisplayName") != f"sim-{item['request_token']['S'][:20]}":
        return {"status": "IGNORED"}
    if item["status"]["S"] == "START_PENDING":
        raise RuntimeError("Execution ARN has not been persisted yet")
    decision = "KEEP_CHAMPIONS" if state == "Succeeded" else "TRAINING_INCOMPLETE"
    try:
        ddb.update_item(
            TableName=table, Key=key,
            UpdateExpression="SET #status = :terminal, decision = :decision",
            ConditionExpression="#status = :started AND execution_arn = :arn",
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={
                ":terminal": {"S": state.upper()}, ":started": {"S": "STARTED"},
                ":decision": {"S": decision}, ":arn": {"S": arn},
            },
        )
    except ClientError as exc:
        if not conditional_failure(exc):
            raise
        return {"status": "IGNORED", "batch_id": batch}
    return {"status": state.upper(), "batch_id": batch, "decision": decision}
