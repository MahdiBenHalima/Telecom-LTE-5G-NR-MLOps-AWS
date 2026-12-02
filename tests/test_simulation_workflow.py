import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from lambda_v4 import simulation_workflow as workflow


BATCH = "batch-simulation-test"
PIPELINE_ARN = f"arn:aws:sagemaker:us-east-1:000000000000:pipeline/{workflow.PIPELINE}"
ARN = f"{PIPELINE_ARN}/execution/test"
TABLE = "test-table"


@pytest.fixture
def services(tmp_path):
    digest = hashlib.sha256(b"verified input").hexdigest()
    for tech in ("lte", "nr"):
        (tmp_path / f"{tech}_radio_clean.csv").write_bytes(b"verified input")
    validator = SimpleNamespace(BUCKET="test-bucket", validate_batch=Mock(return_value={
        "integrity_valid": True, "valid": True, "training_eligible": True,
        "automatic_training_authorized": False,
        "training_policy": {"simulation_validation_passed": True},
        "datasets": {tech: {"sha256": digest} for tech in ("lte", "nr")},
    }))
    s3, ddb, sm = Mock(), Mock(), Mock()
    ddb.get_item.return_value = {}
    sm.get_paginator.return_value.paginate.return_value = []
    sm.start_pipeline_execution.return_value = {"PipelineExecutionArn": ARN}
    return ddb, sm, s3, validator, tmp_path


def launch(services, version=1):
    ddb, sm, s3, validator, directory = services
    return workflow.launch(BATCH, version, TABLE, ddb, sm, validator, directory, lambda: s3)


def test_blocks_unvalidated_or_production_input(services):
    ddb, sm, s3, validator, _ = services
    validator.validate_batch.return_value["automatic_training_authorized"] = True
    assert launch(services)["status"] == "BLOCKED"
    ddb.put_item.assert_not_called()
    s3.put_object.assert_not_called()
    sm.start_pipeline_execution.assert_not_called()


def test_retries_the_same_sagemaker_request_after_a_lost_response(services):
    ddb, sm, s3, validator, _ = services
    sm.start_pipeline_execution.side_effect = [TimeoutError(), {"PipelineExecutionArn": ARN}]
    with pytest.raises(TimeoutError):
        launch(services)
    item = ddb.put_item.call_args.kwargs["Item"]
    ddb.get_item.return_value = {"Item": item}

    assert launch(services, version=2)["execution_arn"] == ARN
    first, retry = sm.start_pipeline_execution.call_args_list
    assert first == retry
    assert retry.kwargs["PipelineVersionId"] == 1
    assert retry.kwargs["PipelineName"] == workflow.PIPELINE
    plan = json.loads(item["plan"]["S"])
    assert "datasets/validated-simulation/" in plan["parameters"]["InputLTE"]
    assert s3.put_object.call_count == 2
    validator.validate_batch.assert_called_once()


def test_competing_claim_uses_winning_plan_and_completed_duplicate_is_ignored(services):
    ddb, sm, _, _, _ = services
    launch(services)
    winner = ddb.put_item.call_args.kwargs["Item"]
    ddb.get_item.side_effect = [{}, {"Item": winner}]
    ddb.put_item.side_effect = ClientError(
        {"Error": {"Code": "ConditionalCheckFailedException"}}, "PutItem",
    )

    launch(services, version=2)
    assert sm.start_pipeline_execution.call_args_list[0] == sm.start_pipeline_execution.call_args_list[1]
    ddb.get_item.side_effect = None
    ddb.get_item.return_value = {"Item": {**winner, "status": {"S": "STARTED"}}}

    assert launch(services)["status"] == "DUPLICATE"
    assert sm.start_pipeline_execution.call_count == 2


@pytest.mark.parametrize(("state", "decision"), [
    ("Succeeded", "KEEP_CHAMPIONS"), ("Failed", "TRAINING_INCOMPLETE"), ("Stopped", "TRAINING_INCOMPLETE"),
])
def test_terminal_decision_and_repeated_delivery(services, state, decision):
    ddb, sm, _, _, _ = services
    token = "a" * 64
    ddb.get_item.return_value = {"Item": {"status": {"S": "STARTED"}, "request_token": {"S": token}}}
    sm.describe_pipeline_execution.return_value = {
        "PipelineExecutionDescription": f"radio-mlops-simulation:{BATCH}",
        "PipelineExecutionDisplayName": f"sim-{token[:20]}",
        "PipelineExecutionStatus": state,
    }
    detail = {"pipelineExecutionArn": ARN, "currentPipelineExecutionStatus": state}

    assert workflow.record_terminal(detail, TABLE, ddb, sm)["decision"] == decision
    values = ddb.update_item.call_args.kwargs["ExpressionAttributeValues"]
    assert values[":arn"] == {"S": ARN}
    assert values[":terminal"] == {"S": state.upper()}

    ddb.update_item.side_effect = ClientError(
        {"Error": {"Code": "ConditionalCheckFailedException"}}, "UpdateItem",
    )
    assert workflow.record_terminal(detail, TABLE, ddb, sm)["status"] == "IGNORED"


def test_pending_launch_recovers_existing_execution_without_start(services):
    ddb, sm, _, _, _ = services
    launch(services)
    item = ddb.put_item.call_args.kwargs["Item"]
    plan = json.loads(item["plan"]["S"])
    token = item["request_token"]["S"]
    ddb.get_item.return_value = {"Item": item}
    sm.start_pipeline_execution.reset_mock()
    sm.get_paginator.side_effect = [
        Mock(paginate=Mock(return_value=[{"PipelineExecutionSummaries": [{
            "PipelineExecutionDisplayName": f"sim-{token[:20]}",
            "PipelineExecutionArn": ARN,
        }]}])),
        Mock(paginate=Mock(return_value=[{"PipelineParameters": [
            {"Name": key, "Value": value} for key, value in plan["parameters"].items()
        ]}])),
    ]
    sm.describe_pipeline_execution.return_value = {
        "PipelineExecutionDescription": f"radio-mlops-simulation:{BATCH}",
        "PipelineVersionId": plan["version"],
    }

    assert launch(services)["execution_arn"] == ARN
    sm.start_pipeline_execution.assert_not_called()
