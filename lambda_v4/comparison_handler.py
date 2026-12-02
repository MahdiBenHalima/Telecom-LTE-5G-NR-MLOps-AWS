import logging
import os

import boto3

from src.sagemaker.compare_simulation_completion import REGION, compare_completion

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def lambda_handler(event, context):
    result = compare_completion(
        event, s3=boto3.client("s3", region_name=REGION),
        sm=boto3.client("sagemaker", region_name=REGION),
        ddb=boto3.client("dynamodb", region_name=REGION),
        table=os.environ["DDB_TABLE"],
    )
    logger.info("comparison_status=%s", result["status"])
    return {"status": result["status"]}
