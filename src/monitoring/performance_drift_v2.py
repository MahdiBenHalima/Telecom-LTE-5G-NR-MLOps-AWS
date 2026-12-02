
import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def normalize_timestamp(value):
    if not value:
        return ""

    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(
            timezone.utc
        ).isoformat()

    except (ValueError, TypeError):
        return str(value)


def detect_drift(
    db_path: str,
    window_size: int = 12,
    threshold: float = 0.30,
):
    if window_size < 1:
        raise ValueError("window_size must be >= 1")

    if threshold < 0:
        raise ValueError("threshold must be >= 0")

    db = Path(db_path)

    if not db.is_file():
        raise FileNotFoundError(db)

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": str(db),
        "window_size": window_size,
        "threshold": threshold,
        "method": "fixed_reference_unique_historical_samples",
        "technologies": {},
    }

    with sqlite3.connect(
        f"file:{db.resolve().as_posix()}?mode=ro",
        uri=True,
    ) as connection:

        for technology in ("LTE", "NR"):

            rows = connection.execute(
                """
                SELECT
                    id,
                    base_station,
                    sector,
                    timestamp,
                    prediction_timestamp,
                    absolute_error
                FROM predictions
                WHERE technology = ?
                  AND actual_rb IS NOT NULL
                  AND absolute_error IS NOT NULL
                ORDER BY prediction_timestamp ASC, id ASC
                """,
                (technology,),
            ).fetchall()

            unique_rows = []
            seen = set()

            for row in rows:
                (
                    row_id,
                    base_station,
                    sector,
                    source_timestamp,
                    prediction_timestamp,
                    error,
                ) = row

                key = (
                    technology,
                    base_station,
                    sector,
                    normalize_timestamp(
                        source_timestamp
                    ),
                )

                if key in seen:
                    continue

                seen.add(key)

                unique_rows.append({
                    "id": row_id,
                    "source_timestamp": (
                        source_timestamp
                    ),
                    "prediction_timestamp": (
                        prediction_timestamp
                    ),
                    "absolute_error": float(error),
                })

            required = window_size * 2

            if len(unique_rows) < required:
                report["technologies"][technology] = {
                    "status": "INSUFFICIENT_DATA",
                    "unique_samples": len(unique_rows),
                    "required": required,
                    "duplicates_ignored": (
                        len(rows) - len(unique_rows)
                    ),
                }
                continue

            reference = unique_rows[:window_size]
            recent = unique_rows[-window_size:]

            # Both windows must be disjoint.
            reference_ids = {
                row["id"] for row in reference
            }

            recent_ids = {
                row["id"] for row in recent
            }

            if reference_ids & recent_ids:
                raise RuntimeError(
                    "Reference and recent windows overlap"
                )

            reference_mae = sum(
                row["absolute_error"]
                for row in reference
            ) / len(reference)

            recent_mae = sum(
                row["absolute_error"]
                for row in recent
            ) / len(recent)

            if reference_mae == 0:
                increase = (
                    0.0 if recent_mae == 0 else None
                )
                drift = recent_mae > 0
            else:
                increase = (
                    recent_mae - reference_mae
                ) / reference_mae

                drift = increase > threshold

            report["technologies"][technology] = {
                "status": (
                    "DRIFT_DETECTED"
                    if drift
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
                    if increase is None
                    else round(increase * 100, 2)
                ),
                "reference_count": len(reference),
                "recent_count": len(recent),
                "unique_samples": len(unique_rows),
                "duplicates_ignored": (
                    len(rows) - len(unique_rows)
                ),
                "reference_start": (
                    reference[0]["prediction_timestamp"]
                ),
                "recent_end": (
                    recent[-1]["prediction_timestamp"]
                ),
            }

    return report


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
        default="data/performance_drift_v2_report.json",
    )

    args = parser.parse_args()

    report = detect_drift(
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

    print(json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ))

    print(
        f"\nDRIFT_V2_REPORT_SAVED: {output}"
    )


if __name__ == "__main__":
    main()
