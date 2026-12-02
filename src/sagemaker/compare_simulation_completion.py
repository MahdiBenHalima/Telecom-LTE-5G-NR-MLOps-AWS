"""Persist one independent comparison per successful simulation execution."""

import argparse
import hashlib
import io
import json
import os
import re
import tarfile
from pathlib import Path
from zipfile import ZipFile

import boto3
import joblib
from botocore.exceptions import ClientError

from src.sagemaker.compare_registered_versions import champion_version, load_registered_model
from src.sagemaker.compare_zenodo_holdout import ARCHIVE_MD5, BUCKET, MEMBERS, REGION, SOURCE, evaluate
from src.sagemaker.orchestrator_simulation import PIPELINE_NAME, check_success, get_steps

EVENT_TYPE = "SageMaker Model Building Pipeline Execution Status Change"
AUDITED_SOURCES = {
    "lte": "7f8c992c9ceb1594f1a77e1d2ff6a006160849ba9788b55c821bc354f186b7c2",
    "nr": "f655d488809d953a6a72f3971c39c109dfc4fc756e573e8462dea42f7ec40b3e",
}


def read_object(s3, bucket, key):
    with s3.get_object(Bucket=bucket, Key=key)["Body"] as body:
        return body.read()


def compare_completion(event, *, s3, sm, ddb, table, archive_path=None, data_bucket=None):
    detail = event.get("detail", {})
    if (
        event.get("source") != "aws.sagemaker"
        or event.get("detail-type") != EVENT_TYPE
        or detail.get("currentPipelineExecutionStatus") != "Succeeded"
    ):
        return {"status": "IGNORED"}
    arn = detail.get("pipelineExecutionArn", "")
    if not isinstance(arn, str) or f":pipeline/{PIPELINE_NAME}/execution/" not in arn:
        return {"status": "IGNORED"}
    key = {"batch_id": {"S": f"simulation-holdout#{arn}"}}

    def read_report():
        item = ddb.get_item(TableName=table, Key=key, ConsistentRead=True).get("Item")
        return json.loads(item["report_json"]["S"]) if item else None

    previous = read_report()
    if previous is not None:
        return {"status": "DUPLICATE", "report": previous}
    description = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
    match = re.fullmatch(
        r"radio-mlops-simulation:(batch-[A-Za-z0-9_-]{8,60})",
        description.get("PipelineExecutionDescription", ""),
    )
    if not match or description["PipelineExecutionStatus"] != "Succeeded":
        return {"status": "IGNORED"}
    batch = match.group(1)
    launch_key = {"batch_id": {"S": f"simulation-launch#{batch}"}}
    launch = ddb.get_item(TableName=table, Key=launch_key, ConsistentRead=True).get("Item", {})
    if launch.get("execution_arn", {}).get("S") != arn:
        return {"status": "IGNORED"}

    data_bucket = data_bucket or os.environ["SIMULATION_DATA_BUCKET"]
    manifest = json.loads(read_object(s3, data_bucket, f"datasets/incoming/{batch}/manifest.json"))
    plan = json.loads(launch["plan"]["S"])["parameters"]
    sources = manifest.get("source_sha256")
    if not (
        sources == AUDITED_SOURCES
        and manifest.get("source_window") == {
            "start_exclusive": "2025-04-14T07:15:00+00:00",
            "end_inclusive": "2025-05-05T07:15:00+00:00",
        }
        and all(
            plan.get(f"Input{tech.upper()}") ==
            f"s3://{data_bucket}/datasets/validated-simulation/{batch}/{manifest[tech]['sha256']}/{tech}_radio_clean.csv"
            for tech in MEMBERS
        )
    ):
        return {"status": "PROVENANCE_NOT_VERIFIED"}

    steps = get_steps(sm, arn)
    check_success(steps)
    raw = (archive_path.read_bytes() if archive_path is not None else
           read_object(s3, data_bucket, "evaluation/zenodo/Dataset_01.zip"))
    if hashlib.md5(raw).hexdigest() != ARCHIVE_MD5:
        raise ValueError("Unexpected Zenodo dataset archive")
    run_id = arn.rsplit("/", 1)[-1]

    def compare_technology(archive, tech):
        def load_model(role):
            if role == "champion":
                version = champion_version(s3, tech)
                model, digest, _, metadata = load_registered_model(s3, tech, version)
                if metadata.get("pipeline_execution_id") != os.environ["CHAMPION_EXECUTION_ID"]:
                    raise ValueError(f"{tech}: champion provenance requires a new audit")
                return model, digest, version, metadata["pipeline_execution_id"]
            job_arn = steps[f"Train{tech.upper()}"]["Metadata"]["TrainingJob"]["Arn"]
            job = sm.describe_training_job(TrainingJobName=job_arn.rsplit("/", 1)[-1])
            uri = job["ModelArtifacts"]["S3ModelArtifacts"]
            bucket, object_key = uri.removeprefix("s3://").split("/", 1)
            artifact = read_object(s3, bucket, object_key)
            with tarfile.open(fileobj=io.BytesIO(artifact), mode="r:gz") as model_tar:
                with model_tar.extractfile(f"{tech}_xgboost.joblib") as member:
                    model = joblib.load(io.BytesIO(member.read()))
            return model, hashlib.sha256(artifact).hexdigest(), None, run_id

        return evaluate(archive, s3, tech, model_loader=load_model)

    with ZipFile(io.BytesIO(raw)) as archive:
        results = {tech: compare_technology(archive, tech) for tech in MEMBERS}
    report = {
        "batch_id": batch, "execution_arn": arn, "model_registry_bucket": BUCKET,
        "test_source": SOURCE, "test_archive_md5": ARCHIVE_MD5,
        "results": results, "decision": "KEEP_CHAMPIONS", "promotion_authorized": False,
    }
    try:
        ddb.put_item(
            TableName=table,
            Item={**key, "execution_arn": {"S": arn}, "decision": {"S": report["decision"]},
                  "report_json": {"S": json.dumps(report, allow_nan=False)}},
            ConditionExpression="attribute_not_exists(batch_id)",
        )
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ConditionalCheckFailedException":
            raise
        previous = read_report()
        if previous is None:
            raise
        return {"status": "DUPLICATE", "report": previous}
    return {"status": "RECORDED", "report": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    session = boto3.Session(region_name=REGION)
    result = compare_completion(
        json.loads(args.event.read_text(encoding="utf-8-sig")),
        s3=session.client("s3"), sm=session.client("sagemaker"), ddb=session.client("dynamodb"),
        table=args.table, archive_path=args.archive,
    )
    if "report" not in result:
        parser.exit(1, result["status"] + "\n")
    args.output.write_text(json.dumps(result["report"], indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["status"])


if __name__ == "__main__":
    main()
