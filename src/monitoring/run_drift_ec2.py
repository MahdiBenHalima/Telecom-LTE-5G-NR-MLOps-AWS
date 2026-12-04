
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path("/opt/radio-mlops-simulation")
SCRIPTS = ROOT / "scripts" / "monitoring"
REPORTS = ROOT / "monitoring-reports"
DATA = ROOT / "data"

NAMESPACE = "RadioMLOps/Simulation"
REGION = "us-east-1"


def run(command):
    subprocess.run(command, check=True)


def add_metric(metrics, name, value, dimensions, unit="None"):
    number = float(value)

    if not math.isfinite(number):
        raise ValueError(f"Invalid metric: {name}")

    metrics.append({
        "MetricName": name,
        "Dimensions": [
            {"Name": key, "Value": val}
            for key, val in dimensions.items()
        ],
        "Value": number,
        "Unit": unit
    })


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    performance_report = REPORTS / "performance_drift_v2_report.json"
    data_report = REPORTS / "data_drift_report.json"

    print("=== PERFORMANCE DRIFT ===", flush=True)

    run([
        sys.executable,
        str(SCRIPTS / "performance_drift_v2.py"),
        "--db",
        str(DATA / "simulation_monitoring.db"),
        "--window", "12",
        "--threshold", "0.30",
        "--output", str(performance_report)
    ])

    print("=== DATA DRIFT ===", flush=True)

    run([
        sys.executable,
        str(SCRIPTS / "data_drift.py"),
        "--db",
        str(DATA / "simulation_kpi.db"),
        "--window", "100",
        "--threshold", "0.20",
        "--output", str(data_report)
    ])

    performance = json.loads(
        performance_report.read_text(encoding="utf-8")
    )

    data = json.loads(
        data_report.read_text(encoding="utf-8")
    )

    metrics = []

    for tech, result in performance["technologies"].items():
        status = result.get("status")

        print("PERFORMANCE_STATUS:", tech, status, flush=True)

        if status not in ("STABLE", "DRIFT_DETECTED"):
            continue

        increase = result.get("relative_increase_pct")

        if increase is not None:
            add_metric(
                metrics,
                "PerformanceMAEIncreasePct",
                increase,
                {"Technology": tech},
                "Percent"
            )

        add_metric(
            metrics,
            "PerformanceDriftDetected",
            int(status == "DRIFT_DETECTED"),
            {"Technology": tech},
            "Count"
        )

    for tech, result in data["technologies"].items():
        for feature, item in result.get("features", {}).items():
            status = item.get("status")

            if status not in ("STABLE", "DRIFT_DETECTED"):
                print("SKIPPED:", tech, feature, status, flush=True)
                continue

            psi = item.get("psi")

            if psi is None:
                continue

            dimensions = {
                "Technology": tech,
                "Feature": feature
            }

            add_metric(
                metrics,
                "DataDriftPSI",
                psi,
                dimensions
            )

            add_metric(
                metrics,
                "DataDriftDetected",
                int(status == "DRIFT_DETECTED"),
                dimensions,
                "Count"
            )

    print("METRICS_TO_PUBLISH:", len(metrics), flush=True)

    if not metrics:
        raise RuntimeError("No valid drift metrics to publish")

    run([
        "aws",
        "cloudwatch",
        "put-metric-data",
        "--namespace", NAMESPACE,
        "--metric-data", json.dumps(metrics),
        "--region", REGION
    ])

    print("DRIFT_CLOUDWATCH_PUBLISH_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
