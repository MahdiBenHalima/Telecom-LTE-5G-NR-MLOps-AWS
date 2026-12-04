
import argparse
import json
import math

from datetime import datetime, timezone
from pathlib import Path


NAMESPACE = "RadioMLOps/Simulation"


def load_report(path):
    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Report not found: {file_path}"
        )

    with file_path.open(
        "r", encoding="utf-8"
    ) as file:
        report = json.load(file)

    if not isinstance(
        report.get("technologies"), dict
    ):
        raise ValueError(
            f"Invalid report: {file_path}"
        )

    return report


def metric(name, value, dimensions, unit="None"):
    number = float(value)

    if not math.isfinite(number):
        raise ValueError(
            f"Invalid metric value: {name}"
        )

    return {
        "MetricName": name,
        "Dimensions": [
            {
                "Name": key,
                "Value": str(val),
            }
            for key, val in dimensions.items()
        ],
        "Timestamp": datetime.now(
            timezone.utc
        ),
        "Value": number,
        "Unit": unit,
    }


def build_metrics(performance, data_drift):
    metrics = []

    # Performance Drift
    for technology, result in (
        performance["technologies"].items()
    ):
        if result.get("status") not in (
            "STABLE",
            "DRIFT_DETECTED",
        ):
            continue

        dimensions = {
            "Technology": technology,
        }

        increase = result.get(
            "relative_increase_pct"
        )

        if increase is not None:
            metrics.append(
                metric(
                    "PerformanceMAEIncreasePct",
                    increase,
                    dimensions,
                    "Percent",
                )
            )

        metrics.append(
            metric(
                "PerformanceDriftDetected",
                int(
                    result["status"]
                    == "DRIFT_DETECTED"
                ),
                dimensions,
                "Count",
            )
        )

    # Data Drift
    for technology, result in (
        data_drift["technologies"].items()
    ):
        for feature, feature_result in (
            result.get("features", {}).items()
        ):
            if feature_result.get("status") not in (
                "STABLE",
                "DRIFT_DETECTED",
            ):
                continue

            dimensions = {
                "Technology": technology,
                "Feature": feature,
            }

            psi = feature_result.get("psi")

            if psi is None:
                continue

            metrics.append(
                metric(
                    "DataDriftPSI",
                    psi,
                    dimensions,
                )
            )

            metrics.append(
                metric(
                    "DataDriftDetected",
                    int(
                        feature_result["status"]
                        == "DRIFT_DETECTED"
                    ),
                    dimensions,
                    "Count",
                )
            )

    return metrics


def publish(metrics, region):
    import boto3

    client = boto3.client(
        "cloudwatch",
        region_name=region,
    )

    # CloudWatch PutMetricData:
    # maximum 1000 metric data per request.
    for start in range(0, len(metrics), 1000):
        batch = metrics[start:start + 1000]

        client.put_metric_data(
            Namespace=NAMESPACE,
            MetricData=batch,
        )

        print(
            f"CLOUDWATCH_BATCH_PUBLISHED: "
            f"{len(batch)} metrics"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--performance-report",
        default="data/performance_drift_v2_report.json",
    )

    parser.add_argument(
        "--data-report",
        default="data/data_drift_report.json",
    )

    parser.add_argument(
        "--region",
        default="us-east-1",
    )

    parser.add_argument(
        "--publish",
        action="store_true",
        help="Publish metrics to AWS CloudWatch",
    )

    args = parser.parse_args()

    performance = load_report(
        args.performance_report
    )

    data_drift = load_report(
        args.data_report
    )

    metrics = build_metrics(
        performance,
        data_drift,
    )

    print(
        f"NAMESPACE: {NAMESPACE}"
    )

    print(
        f"REGION: {args.region}"
    )

    print(
        f"METRICS_PREPARED: {len(metrics)}"
    )

    for item in metrics:
        print(
            f"{item['MetricName']} "
            f"{item['Dimensions']} "
            f"VALUE={item['Value']}"
        )

    if args.publish:
        if not metrics:
            raise RuntimeError(
                "No valid metrics to publish"
            )

        publish(
            metrics,
            args.region,
        )

        print(
            "DRIFT_CLOUDWATCH_PUBLISH_SUCCESS"
        )

    else:
        print(
            "DRY_RUN_ONLY: no metrics published"
        )


if __name__ == "__main__":
    main()
