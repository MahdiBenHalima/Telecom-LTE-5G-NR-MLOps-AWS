
import argparse
import json
import math
import sqlite3

from contextlib import closing
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

from src.prediction_store import initialize_database


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DB = (
    PROJECT_ROOT
    / "data"
    / "multi_stream_monitoring_v2.db"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "data"
    / "monitoring_reports"
)

BASELINE_MAE = {
    "LTE": 3.289134,
    "NR": 1.683482,
}

DEFAULT_MAX_MAE_RATIO = 1.30
DEFAULT_MIN_SAMPLES = 30


def utc_now():
    return datetime.now(
        timezone.utc
    )


def calculate_monitoring(
    technology,
    db_path=DEFAULT_DB,
    window_hours=24,
    min_samples=DEFAULT_MIN_SAMPLES,
    max_mae_ratio=DEFAULT_MAX_MAE_RATIO,
):
    technology = str(technology).upper()

    if technology not in ("LTE", "NR"):
        raise ValueError(
            "Technology must be LTE or NR"
        )

    if window_hours <= 0:
        raise ValueError(
            "window_hours must be positive"
        )

    if min_samples < 1:
        raise ValueError(
            "min_samples must be >= 1"
        )

    if max_mae_ratio <= 0:
        raise ValueError(
            "max_mae_ratio must be positive"
        )

    db_path = Path(db_path)

    initialize_database(db_path)

    now = utc_now()

    window_start = now - timedelta(
        hours=window_hours
    )

    # SQLite CURRENT_TIMESTAMP uses UTC.
    # evaluated_at is stored as:
    # YYYY-MM-DD HH:MM:SS

    start_str = window_start.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    end_str = now.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    query = """
        SELECT
            technology,
            model_version,
            predicted_rb,
            actual_rb,
            absolute_error,
            missing_feature_count,
            complete_history,
            was_clipped,
            evaluated_at
        FROM predictions
        WHERE technology = ?
          AND evaluated_at >= ?
          AND evaluated_at <= ?
          AND actual_rb IS NOT NULL
        ORDER BY evaluated_at
    """

    with closing(
        sqlite3.connect(db_path)
    ) as conn:

        df = pd.read_sql_query(
            query,
            conn,
            params=(
                technology,
                start_str,
                end_str,
            ),
        )

    baseline_mae = BASELINE_MAE[technology]

    max_allowed_mae = (
        baseline_mae * max_mae_ratio
    )

    results = []

    if not df.empty:

        for version, group in df.groupby(
            "model_version"
        ):

            actual = pd.to_numeric(
                group["actual_rb"],
                errors="coerce",
            )

            predicted = pd.to_numeric(
                group["predicted_rb"],
                errors="coerce",
            )

            valid = (
                actual.notna()
                & predicted.notna()
            )

            actual = actual[valid]
            predicted = predicted[valid]

            count = len(actual)

            if count == 0:
                continue

            errors = actual - predicted

            mae = float(
                errors.abs().mean()
            )

            rmse = float(
                math.sqrt(
                    (errors ** 2).mean()
                )
            )

            valid_group = group.loc[valid]

            incomplete_history_rate = float(
                (
                    valid_group[
                        "complete_history"
                    ] == 0
                ).mean()
            )

            clipping_rate = float(
                (
                    valid_group[
                        "was_clipped"
                    ] == 1
                ).mean()
            )

            missing_feature_rate = float(
                (
                    valid_group[
                        "missing_feature_count"
                    ] > 0
                ).mean()
            )

            if count < min_samples:
                status = "INSUFFICIENT_DATA"

            elif mae > max_allowed_mae:
                status = "DEGRADATION_DETECTED"

            else:
                status = "HEALTHY"

            results.append({
                "technology": technology,
                "model_version": str(version),
                "evaluated_predictions": count,
                "mae": round(mae, 6),
                "rmse": round(rmse, 6),
                "baseline_mae": baseline_mae,
                "max_allowed_mae": round(
                    max_allowed_mae,
                    6,
                ),
                "mae_ratio": round(
                    mae / baseline_mae,
                    6,
                ),
                "incomplete_history_rate": round(
                    incomplete_history_rate,
                    6,
                ),
                "missing_feature_rate": round(
                    missing_feature_rate,
                    6,
                ),
                "clipping_rate": round(
                    clipping_rate,
                    6,
                ),
                "status": status,
            })

    if not results:
        results.append({
            "technology": technology,
            "model_version": None,
            "evaluated_predictions": 0,
            "mae": None,
            "rmse": None,
            "baseline_mae": baseline_mae,
            "max_allowed_mae": round(
                max_allowed_mae,
                6,
            ),
            "mae_ratio": None,
            "incomplete_history_rate": None,
            "missing_feature_rate": None,
            "clipping_rate": None,
            "status": "INSUFFICIENT_DATA",
        })

    return {
        "generated_at": now.isoformat(),
        "technology": technology,
        "window_hours": window_hours,
        "min_samples": min_samples,
        "models": results,
    }


def save_monitoring_report(report):
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    technology = report[
        "technology"
    ].lower()

    timestamp = utc_now().strftime(
        "%Y%m%dT%H%M%SZ"
    )

    path = REPORT_DIR / (
        f"{technology}_monitoring_{timestamp}.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return path


def main():
    parser = argparse.ArgumentParser(
        description="LTE/NR monitoring engine"
    )

    parser.add_argument(
        "--technology",
        choices=["lte", "nr", "all"],
        default="all",
    )

    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB),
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
        "--max-mae-ratio",
        type=float,
        default=1.30,
    )

    args = parser.parse_args()

    technologies = (
        ["LTE", "NR"]
        if args.technology == "all"
        else [args.technology.upper()]
    )

    for technology in technologies:

        report = calculate_monitoring(
            technology=technology,
            db_path=args.db_path,
            window_hours=args.window_hours,
            min_samples=args.min_samples,
            max_mae_ratio=args.max_mae_ratio,
        )

        path = save_monitoring_report(
            report
        )

        print("=" * 65)
        print(
            f"MONITORING {technology}"
        )
        print("=" * 65)

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        print("Report:", path)


if __name__ == "__main__":
    main()
