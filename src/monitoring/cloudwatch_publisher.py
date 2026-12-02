
import argparse
import json
import math
import os

import boto3

from botocore.exceptions import ClientError

from src.monitoring.drift_detector import (
    calculate_monitoring,
)


REGION = os.getenv(
    "AWS_REGION",
    "us-east-1",
)

NAMESPACE = os.getenv(
    "CLOUDWATCH_NAMESPACE",
    "RadioMLOps",
)


def build_metric_data(report):
    """
    Transform monitoring results into
    CloudWatch custom metrics.
    """

    metric_data = []

    for model in report["models"]:
        technology = model["technology"]
        version = model["model_version"]
        status = model["status"]

        # Do not publish MAE/RMSE when
        # insufficient data is available.
        if status == "INSUFFICIENT_DATA":
            continue

        dimensions = [
            {
                "Name": "Technology",
                "Value": technology,
            },
            {
                "Name": "ModelVersion",
                "Value": str(version),
            },
        ]

        values = {
            "MAE": model["mae"],
            "RMSE": model["rmse"],
            "MAERatio": model["mae_ratio"],
            "MissingFeatureRate": (
                model["missing_feature_rate"]
            ),
            "IncompleteHistoryRate": (
                model["incomplete_history_rate"]
            ),
            "ClippingRate": (
                model["clipping_rate"]
            ),
            "EvaluatedPredictions": (
                model["evaluated_predictions"]
            ),
            "PerformanceDegradation": (
                1
                if status == "DEGRADATION_DETECTED"
                else 0
            ),
        }

        for name, value in values.items():

            if value is None:
                continue

            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                continue

            metric_data.append({
                "MetricName": name,
                "Dimensions": dimensions,
                "Value": numeric_value,
                "Unit": (
                    "Count"
                    if name == "EvaluatedPredictions"
                    else "None"
                ),
            })

    return metric_data


def publish_metrics(
    metric_data,
    execute=False,
):
    """
    Dry-run by default.

    --execute enables CloudWatch publishing.
    """

    if not metric_data:
        print(
            "No eligible metrics to publish."
        )

        return {
            "status": "NO_DATA",
            "metric_count": 0,
        }

    if not execute:
        print(
            json.dumps(
                metric_data,
                indent=2,
            )
        )

        return {
            "status": "DRY_RUN",
            "metric_count": len(metric_data),
        }

    client = boto3.client(
        "cloudwatch",
        region_name=REGION,
    )

    published = 0

    # CloudWatch accepts batches of
    # up to 1000 metric data items.
    for start in range(
        0,
        len(metric_data),
        1000,
    ):
        batch = metric_data[
            start:start + 1000
        ]

        try:
            client.put_metric_data(
                Namespace=NAMESPACE,
                MetricData=batch,
            )

        except ClientError as exc:
            raise RuntimeError(
                "CloudWatch metric publication failed"
            ) from exc

        published += len(batch)

    return {
        "status": "PUBLISHED",
        "metric_count": published,
        "namespace": NAMESPACE,
        "region": REGION,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Publish LTE/NR monitoring "
            "metrics to CloudWatch"
        )
    )

    parser.add_argument(
        "--technology",
        choices=["lte", "nr", "all"],
        default="all",
    )

    parser.add_argument(
        "--window-hours",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--min-samples",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    technologies = (
        ["LTE", "NR"]
        if args.technology == "all"
        else [args.technology.upper()]
    )

    all_metrics = []

    for technology in technologies:

        report = calculate_monitoring(
            technology=technology,
            window_hours=args.window_hours,
            min_samples=args.min_samples,
        )

        metrics = build_metric_data(
            report
        )

        all_metrics.extend(metrics)

        print(
            f"{technology}: "
            f"{len(metrics)} metrics prepared"
        )

    result = publish_metrics(
        all_metrics,
        execute=args.execute,
    )

    print(
        json.dumps(
            result,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
