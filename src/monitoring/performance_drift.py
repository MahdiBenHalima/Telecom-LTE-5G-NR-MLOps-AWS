
import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def detect_performance_drift(
    db_path: str,
    window_size: int = 12,
    threshold: float = 0.30,
) -> dict:
    if window_size < 1:
        raise ValueError("window_size must be >= 1")

    if threshold < 0:
        raise ValueError("threshold must be >= 0")

    database = Path(db_path)

    if not database.is_file():
        raise FileNotFoundError(
            f"Monitoring database not found: {database}"
        )

    results = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": str(database),
        "window_size": window_size,
        "threshold": threshold,
        "technologies": {},
    }

    with sqlite3.connect(
        f"file:{database.resolve().as_posix()}?mode=ro",
        uri=True,
    ) as connection:

        for technology in ("LTE", "NR"):

            rows = connection.execute(
                """
                SELECT
                    timestamp,
                    prediction_timestamp,
                    absolute_error
                FROM predictions
                WHERE technology = ?
                  AND actual_rb IS NOT NULL
                  AND absolute_error IS NOT NULL
                ORDER BY
                    prediction_timestamp DESC,
                    id DESC
                LIMIT ?
                """,
                (technology, window_size * 2),
            ).fetchall()

            if len(rows) < window_size * 2:
                results["technologies"][technology] = {
                    "status": "INSUFFICIENT_DATA",
                    "available": len(rows),
                    "required": window_size * 2,
                }
                continue

            recent = rows[:window_size]
            reference = rows[window_size:]

            recent_mae = sum(
                float(row[2]) for row in recent
            ) / window_size

            reference_mae = sum(
                float(row[2]) for row in reference
            ) / window_size

            if reference_mae == 0:
                relative_increase = (
                    0.0 if recent_mae == 0 else None
                )
                drift_detected = recent_mae > 0
            else:
                relative_increase = (
                    recent_mae - reference_mae
                ) / reference_mae

                drift_detected = (
                    relative_increase > threshold
                )

            results["technologies"][technology] = {
                "status": (
                    "DRIFT_DETECTED"
                    if drift_detected
                    else "STABLE"
                ),
                "reference_mae": round(
                    reference_mae, 6
                ),
                "recent_mae": round(
                    recent_mae, 6
                ),
                "relative_increase_pct": (
                    None
                    if relative_increase is None
                    else round(
                        relative_increase * 100, 2
                    )
                ),
                "reference_count": len(reference),
                "recent_count": len(recent),
            }

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--db",
        default="data/simulation_monitoring.db",
    )

    parser.add_argument(
        "--window",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.30,
    )

    parser.add_argument(
        "--output",
        default="data/performance_drift_report.json",
    )

    args = parser.parse_args()

    report = detect_performance_drift(
        db_path=args.db,
        window_size=args.window,
        threshold=args.threshold,
    )

    output = Path(args.output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        f"\nDRIFT_REPORT_SAVED: {output}"
    )


if __name__ == "__main__":
    main()
