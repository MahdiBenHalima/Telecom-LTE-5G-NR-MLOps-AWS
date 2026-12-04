
import json
import os
import sqlite3
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(
    os.getenv(
        "MONITORING_DB_PATH",
        "/opt/radio-mlops/data/multi_stream_monitoring_v2.db"
    )
)

NAMESPACE = "RadioMLOps"
REGION = "us-east-1"

# Fenêtre de suivi : dernières 24 heures
WINDOW_HOURS = 24


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)

    window_start = (
        datetime.now(timezone.utc)
        - timedelta(hours=WINDOW_HOURS)
    ).strftime("%Y-%m-%d %H:%M:%S")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    query = """
            SELECT technology, \
                   SUM( \
                           CASE \
                               WHEN created_at >= ? \
                                   THEN 1 \
                               ELSE 0 END \
                   ) AS total, \
                   SUM( \
                           CASE \
                               WHEN evaluated_at >= ? \
                                   AND actual_rb IS NOT NULL \
                                   AND absolute_error IS NOT NULL \
                                   THEN 1 \
                               ELSE 0 END \
                   ) AS evaluated, \
                   AVG( \
                           CASE \
                               WHEN evaluated_at >= ? \
                                   AND actual_rb IS NOT NULL \
                                   THEN absolute_error \
                               ELSE NULL END \
                   ) AS mae
            FROM predictions
            GROUP BY technology \
            """

    rows = conn.execute(
        query,
        (window_start, window_start, window_start)
    ).fetchall()
    conn.close()

    metrics = []

    for row in rows:
        technology = row["technology"]
        evaluated = int(row["evaluated"] or 0)

        dimensions = [
            {"Name": "Technology", "Value": technology}
        ]

        values = {
            "TotalPredictions": float(row["total"]),
            "EvaluatedPredictions": float(evaluated),
        }

        if evaluated > 0 and row["mae"] is not None:
            values["MAE"] = float(row["mae"])

        for name, value in values.items():
            metrics.append({
                "MetricName": name,
                "Dimensions": dimensions,
                "Value": value,
                "Unit": "None" if name == "MAE" else "Count"
            })

        print(
            f"{technology}: "
            f"total={row['total']}, "
            f"evaluated={evaluated}, "
            f"MAE={row['mae']}"
        )

    if not metrics:
        print("Aucune nouvelle métrique à publier.")
        return

    subprocess.run(
        [
            "aws", "cloudwatch", "put-metric-data",
            "--namespace", NAMESPACE,
            "--metric-data", json.dumps(metrics),
            "--region", REGION
        ],
        check=True
    )

    print("CloudWatch metrics published successfully")


if __name__ == "__main__":
    main()
