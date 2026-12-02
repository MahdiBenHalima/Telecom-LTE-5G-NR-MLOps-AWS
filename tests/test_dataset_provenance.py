
import hashlib
import json
from unittest.mock import MagicMock

import pytest

from src.sagemaker.dataset_provenance import (
    validate_dataset_provenance,
)


RAW = b"raw dataset content"
TRAIN = b"training dataset content"
EVALUATION = b"evaluation dataset content"

PREFIX = "s3://test-bucket/prepared"
RAW_URI = "s3://test-bucket/lte_radio_clean.csv"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def mock_body(data):
    body = MagicMock()
    body.read.side_effect = [
        data,
        b"",
    ]
    return body


def make_environment(
    raw=RAW,
    train=TRAIN,
    evaluation=EVALUATION,
    training_uri=None,
):
    sm = MagicMock()
    s3 = MagicMock()

    steps = {
        "PrepareLTE": {
            "StepStatus": "Succeeded",
            "Metadata": {
                "ProcessingJob": {
                    "Arn": "arn:aws:sagemaker:us-east-1:"
                    "000000000000:processing-job/prepare-lte"
                }
            },
        }
    }

    sm.describe_processing_job.return_value = {
        "ProcessingJobStatus": "Completed",
        "ProcessingOutputConfig": {
            "Outputs": [
                {
                    "OutputName": "prepared",
                    "S3Output": {
                        "S3Uri": PREFIX,
                    },
                }
            ],
        },
        "ProcessingInputs": [
            {
                "S3Input": {
                    "S3Uri": RAW_URI,
                }
            }
        ],
    }

    sm.describe_training_job.return_value = {
        "TrainingJobStatus": "Completed",
        "InputDataConfig": [
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3Uri": (
                            training_uri
                            or f"{PREFIX}/train.csv"
                        ),
                    }
                },
            }
        ],
    }

    summary = {
        "technology": "LTE",
        "status": "prepared_not_trained",
        "split_method": "fixed_chronological",
        "train_rows": 10,
        "evaluation_rows": 5,
        "input_sha256": sha256(RAW),
        "train_sha256": sha256(TRAIN),
        "evaluation_sha256": sha256(EVALUATION),
    }

    objects = {
        f"{PREFIX}/summary.json": json.dumps(
            summary
        ).encode("utf-8"),
        f"{PREFIX}/train.csv": train,
        f"{PREFIX}/evaluation.csv": evaluation,
        RAW_URI: raw,
    }

    def get_object(Bucket, Key):
        uri = f"s3://{Bucket}/{Key}"

        if uri not in objects:
            raise KeyError(uri)

        return {
            "Body": mock_body(objects[uri])
        }

    s3.get_object.side_effect = get_object

    return sm, s3, steps


def run_validation(sm, s3, steps):
    return validate_dataset_provenance(
        sm=sm,
        s3=s3,
        steps=steps,
        technology="lte",
        training_job_name="train-lte",
    )


def test_valid_provenance():
    sm, s3, steps = make_environment()

    result = run_validation(sm, s3, steps)

    assert result["verification_status"] == "verified"
    assert result["input_sha256"] == sha256(RAW)
    assert result["train_sha256"] == sha256(TRAIN)
    assert result["evaluation_sha256"] == sha256(
        EVALUATION
    )


def test_modified_raw_dataset():
    sm, s3, steps = make_environment(
        raw=b"modified raw dataset"
    )

    with pytest.raises(
        RuntimeError,
        match="raw input SHA256 mismatch",
    ):
        run_validation(sm, s3, steps)


def test_modified_training_dataset():
    sm, s3, steps = make_environment(
        train=b"modified training dataset"
    )

    with pytest.raises(
        RuntimeError,
        match="Train dataset SHA256 mismatch",
    ):
        run_validation(sm, s3, steps)


def test_wrong_training_input():
    sm, s3, steps = make_environment(
        training_uri="s3://test-bucket/wrong/train.csv"
    )

    with pytest.raises(
        RuntimeError,
        match="Training job input does not match",
    ):
        run_validation(sm, s3, steps)
