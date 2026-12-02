
import argparse
import json
import math
import sqlite3

from datetime import datetime, timezone
from pathlib import Path


FEATURES = ("rb_utilization", "rrc_users")


def normalize_timestamp(value):
    if value is None:
        return ""

    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(timezone.utc).isoformat()

    except (TypeError, ValueError):
        return str(value)


def percentile(values, fraction):
    values = sorted(values)

    if not values:
        raise ValueError("Empty sample")

    position = fraction * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    weight = position - lower

    return (
        values[lower] * (1 - weight)
        + values[upper] * weight
    )


def calculate_psi(reference, recent, bins=10):
    if not reference or not recent:
        return None

    if bins < 2:
        raise ValueError("bins must be >= 2")

    # Bin boundaries come only from reference data.
    edges = [
        percentile(reference, i / bins)
        for i in range(1, bins)
    ]

    # Remove repeated quantiles.
    edges = sorted(set(edges))

    def counts(values):
        result = [0] * (len(edges) + 1)

        for value in values:
            index = 0

            while (
                index < len(edges)
                and value > edges[index]
            ):
                index += 1

            result[index] += 1

        return result

    ref_counts = counts(reference)
    recent_counts = counts(recent)

    epsilon = 1e-6
    psi = 0.0

    for ref_count, recent_count in zip(
        ref_counts, recent_counts
    ):
        ref_ratio = ref_count / len(reference)
        recent_ratio = recent_count / len(recent)

        ref_ratio = max(ref_ratio, epsilon)
        recent_ratio = max(recent_ratio, epsilon)

        psi += (
            recent_ratio - ref_ratio
        ) * math.log(
            recent_ratio / ref_ratio
        )

    return round(psi, 6)


def get_valid_values(rows, feature):
    values = []

    for row in rows:
        value = row[feature]

        if value is None:
            continue

        try:
            number = float(value)
        except (TypeError, ValueError):
            continue

        if math.isfinite(number):
            values.append(number)

    return values


def detect_data_drift(
    db_path,
    window_size=100,
    threshold=0.20,
):
    if window_size < 100:
        raise ValueError(
            "window_size must be >= 100"
        )

    if threshold < 0:
        raise ValueError(
            "threshold must be >= 0"
        )

    db = Path(db_path)

    if not db.is_file():
        raise FileNotFoundError(db)

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": str(db),
        "method": "fixed_reference_psi",
        "window_size": window_size,
        "threshold": threshold,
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
                    base_station,
                    sector,
                    timestamp,
                    rb_utilization,
                    rrc_users
                FROM kpi_history
                WHERE technology = ?
                ORDER BY
                    timestamp ASC,
                    base_station ASC,
                    sector ASC
                """,
                (technology,),
            ).fetchall()

            unique_rows = []
            seen = set()

            for row in rows:
                (
                    base_station,
                    sector,
                    timestamp,
                    rb_utilization,
                    rrc_users,
                ) = row

                key = (
                    technology,
                    base_station,
                    sector,
                    normalize_timestamp(timestamp),
                )

                if key in seen:
                    continue

                seen.add(key)

                unique_rows.append({
                    "rb_utilization": rb_utilization,
                    "rrc_users": rrc_users,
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

            feature_results = {}
            detected = False
            insufficient_features = False
            available_features = 0

            for feature in FEATURES:

                reference_values = get_valid_values(
                    reference, feature
                )

                recent_values = get_valid_values(
                    recent, feature
                )

                reference_count = len(reference_values)
                recent_count = len(recent_values)

                # Completely absent feature.
                if (
                    reference_count == 0
                    and recent_count == 0
                ):
                    feature_results[feature] = {
                        "status": "NOT_AVAILABLE",
                        "reason": (
                            "Feature has no valid observations "
                            "in either comparison window"
                        ),
                        "reference_valid": 0,
                        "recent_valid": 0,
                    }
                    continue

                # Partially missing feature.
                if (
                    reference_count < window_size
                    or recent_count < window_size
                ):
                    feature_results[feature] = {
                        "status": "INSUFFICIENT_DATA",
                        "reference_valid": reference_count,
                        "recent_valid": recent_count,
                        "required_per_window": window_size,
                    }

                    insufficient_features = True
                    continue

                psi = calculate_psi(
                    reference_values,
                    recent_values,
                )

                feature_drift = psi > threshold

                available_features += 1

                if feature_drift:
                    detected = True

                feature_results[feature] = {
                    "status": (
                        "DRIFT_DETECTED"
                        if feature_drift
                        else "STABLE"
                    ),
                    "psi": psi,
                    "reference_mean": round(
                        sum(reference_values)
                        / reference_count,
                        4,
                    ),
                    "recent_mean": round(
                        sum(recent_values)
                        / recent_count,
                        4,
                    ),
                    "reference_valid": reference_count,
                    "recent_valid": recent_count,
                }

            if detected:
                status = "DRIFT_DETECTED"
            elif insufficient_features:
                status = "INSUFFICIENT_DATA"
            elif available_features == 0:
                status = "NOT_AVAILABLE"
            else:
                status = "STABLE"

            report["technologies"][technology] = {
                "status": status,
                "unique_samples": len(unique_rows),
                "duplicates_ignored": (
                    len(rows) - len(unique_rows)
                ),
                "reference_count": len(reference),
                "recent_count": len(recent),
                "available_features": available_features,
                "features": feature_results,
            }

    return report


def main():
    parser = argparse.ArgumentParser(
        description=(
            "LTE/NR Data Drift Detection using PSI"
        )
    )

    parser.add_argument(
        "--db",
        default="data/simulation_kpi.db",
    )

    parser.add_argument(
        "--window",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--output",
        default="data/data_drift_report.json",
    )

    args = parser.parse_args()

    report = detect_data_drift(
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
        f"\nDATA_DRIFT_REPORT_SAVED: {output}"
    )


if __name__ == "__main__":
    main()
