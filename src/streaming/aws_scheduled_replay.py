
import argparse
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


START = pd.Timestamp("2025-04-26T10:00:00Z")

DEFAULT_CSV = Path("/app/data/aws_simulation_kpi.csv")
DEFAULT_STATE_DB = Path("/app/data/replay_state.db")
DEFAULT_KPI_DB = Path("/app/data/multi_kpi_stream_v2.db")
DEFAULT_MONITORING_DB = Path(
    "/app/data/multi_stream_monitoring_v2.db"
)
DEFAULT_API_URL = "http://127.0.0.1:8000"


def normalize_timestamp(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    return timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def post(api_url, endpoint, payload):
    request = urllib.request.Request(
        api_url.rstrip("/") + endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request, timeout=60
        ) as response:
            body = response.read()
            return response.status, (
                json.loads(body) if body else {}
            )

    except urllib.error.HTTPError as error:
        return error.code, {
            "error": error.read().decode(
                "utf-8", errors="replace"
            )
        }

    except urllib.error.URLError as error:
        return 0, {"error": str(error)}



@contextmanager
def worker_lock(state_db):
    lock_path = Path(str(state_db) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with open(lock_path, "a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            lock_file.write(b"0")
            lock_file.flush()
            lock_file.seek(0)

            try:
                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_NBLCK,
                    1,
                )
            except OSError as error:
                raise RuntimeError(
                    "Another replay worker is running"
                ) from error

            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_UNLCK,
                    1,
                )

        else:
            import fcntl

            try:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except BlockingIOError as error:
                raise RuntimeError(
                    "Another replay worker is running"
                ) from error

            try:
                yield
            finally:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_UN,
                )

def connect_state(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path, timeout=30)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS replay_progress (
            technology TEXT NOT NULL,
            base_station TEXT NOT NULL,
            sector TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            actual_sent INTEGER NOT NULL DEFAULT 0,
            prediction_sent INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (
                technology,
                base_station,
                sector,
                timestamp
            )
        )
    """)

    conn.commit()
    return conn


def get_progress(conn, key):
    row = conn.execute("""
        SELECT actual_sent, prediction_sent
        FROM replay_progress
        WHERE technology = ?
          AND base_station = ?
          AND sector = ?
          AND timestamp = ?
    """, key).fetchone()

    return row if row else (0, 0)


def mark_progress(conn, key, field):
    if field not in (
        "actual_sent", "prediction_sent"
    ):
        raise ValueError("Invalid progress field")

    now = datetime.now(
        timezone.utc
    ).isoformat()

    conn.execute("""
        INSERT OR IGNORE INTO replay_progress (
            technology,
            base_station,
            sector,
            timestamp,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?)
    """, (*key, now))

    conn.execute(
        f"""
        UPDATE replay_progress
        SET {field} = 1,
            updated_at = ?
        WHERE technology = ?
          AND base_station = ?
          AND sector = ?
          AND timestamp = ?
        """,
        (now, *key),
    )

    conn.commit()


def read_only_connection(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Required database missing: {path}"
        )

    return sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=30,
    )


def actual_exists(kpi_db, key):
    with read_only_connection(kpi_db) as conn:
        row = conn.execute("""
            SELECT 1
            FROM kpi_history
            WHERE technology = ?
              AND base_station = ?
              AND sector = ?
              AND timestamp = ?
            LIMIT 1
        """, key).fetchone()

    return row is not None


def prediction_exists(
    monitoring_db,
    key,
    model_version,
):
    with read_only_connection(
        monitoring_db
    ) as conn:
        row = conn.execute("""
            SELECT 1
            FROM predictions
            WHERE technology = ?
              AND base_station = ?
              AND sector = ?
              AND timestamp = ?
              AND model_version = ?
            LIMIT 1
        """, (*key, model_version)).fetchone()

    return row is not None


def load_dataset(csv_path):
    df = pd.read_csv(
        csv_path,
        dtype={
            "technology": str,
            "base_station": str,
            "sector": str,
        },
    )

    required = {
        "technology",
        "base_station",
        "sector",
        "timestamp",
        "rb_utilization",
        "rrc_users",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise",
    )

    df = df[
        df["timestamp"] >= START
    ].copy()

    if df.empty:
        return df

    if not df["technology"].isin(
        ["LTE", "NR"]
    ).all():
        raise ValueError(
            "Unsupported technology in CSV"
        )

    if df[
        [
            "technology",
            "base_station",
            "sector",
            "timestamp",
            "rb_utilization",
        ]
    ].isna().any().any():
        raise ValueError(
            "Missing required KPI values"
        )

    lte = df["technology"] == "LTE"

    if df.loc[
        lte, "rrc_users"
    ].isna().any():
        raise ValueError(
            "Missing LTE rrc_users"
        )

    keys = [
        "technology",
        "base_station",
        "sector",
        "timestamp",
    ]

    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicate KPI observations in CSV"
        )

    return df.sort_values(
        [
            "timestamp",
            "technology",
            "base_station",
            "sector",
        ]
    )


def run(args):
    df = load_dataset(args.csv)

    if df.empty:
        print("No observations.")
        return 0

    state_db = Path(args.state_db)
    kpi_db = Path(
        getattr(args, "kpi_db", DEFAULT_KPI_DB)
    )
    monitoring_db = Path(
        getattr(
            args,
            "monitoring_db",
            DEFAULT_MONITORING_DB,
        )
    )
    model_version = getattr(
        args, "model_version", "v1"
    )

    # Verify required databases before processing.
    for path in (kpi_db, monitoring_db):
        if not path.is_file():
            raise FileNotFoundError(path)

    with worker_lock(state_db):
        conn = connect_state(state_db)

        try:
            for timestamp, group in df.groupby(
                "timestamp", sort=True
            ):
                pending = []

                for row in group.itertuples(
                    index=False
                ):
                    key = (
                        str(row.technology),
                        str(row.base_station),
                        str(row.sector),
                        normalize_timestamp(
                            row.timestamp
                        ),
                    )

                    actual_sent, prediction_sent = (
                        get_progress(conn, key)
                    )

                    # Reconcile against existing data.
                    if not actual_sent and actual_exists(
                        kpi_db, key
                    ):
                        mark_progress(
                            conn, key, "actual_sent"
                        )
                        actual_sent = 1

                    if (
                        not prediction_sent
                        and prediction_exists(
                            monitoring_db,
                            key,
                            model_version,
                        )
                    ):
                        mark_progress(
                            conn,
                            key,
                            "prediction_sent",
                        )
                        prediction_sent = 1

                    if not (
                        actual_sent and prediction_sent
                    ):
                        pending.append(row)

                if not pending:
                    continue

                print(
                    f"PROCESSING: {timestamp}"
                )
                print(
                    f"PENDING: {len(pending)}"
                )

                errors = 0
                actuals_ok = 0
                predictions_ok = 0

                for row in pending:
                    key = (
                        str(row.technology),
                        str(row.base_station),
                        str(row.sector),
                        normalize_timestamp(
                            row.timestamp
                        ),
                    )

                    actual_sent, prediction_sent = (
                        get_progress(conn, key)
                    )

                    payload = {
                        "technology": key[0],
                        "base_station": key[1],
                        "sector": key[2],
                        "timestamp": key[3],
                        "rb_utilization": float(
                            row.rb_utilization
                        ),
                    }

                    if key[0] == "LTE":
                        payload["rrc_users"] = float(
                            row.rrc_users
                        )

                    if not actual_sent:
                        status, result = post(
                            args.api_url,
                            "/actuals",
                            payload,
                        )

                        if 200 <= status < 300:
                            mark_progress(
                                conn,
                                key,
                                "actual_sent",
                            )
                            actuals_ok += 1
                        else:
                            # An ambiguous network failure
                            # may occur after the API commits.
                            if actual_exists(
                                kpi_db, key
                            ):
                                mark_progress(
                                    conn,
                                    key,
                                    "actual_sent",
                                )
                            else:
                                errors += 1
                                print(
                                    "ACTUAL ERROR:",
                                    key,
                                    status,
                                    result,
                                )
                                continue

                    if not prediction_sent:
                        status, result = post(
                            args.api_url,
                            "/predict/raw",
                            payload,
                        )

                        if 200 <= status < 300:
                            mark_progress(
                                conn,
                                key,
                                "prediction_sent",
                            )
                            predictions_ok += 1
                        else:
                            if prediction_exists(
                                monitoring_db,
                                key,
                                model_version,
                            ):
                                mark_progress(
                                    conn,
                                    key,
                                    "prediction_sent",
                                )
                            else:
                                errors += 1
                                print(
                                    "PREDICTION ERROR:",
                                    key,
                                    status,
                                    result,
                                )

                print(
                    "CYCLE SUMMARY:",
                    {
                        "actuals_sent": actuals_ok,
                        "predictions_sent": predictions_ok,
                        "errors": errors,
                    },
                )

                return 1 if errors else 0

            print(
                "REPLAY COMPLETED: "
                "no pending observations"
            )
            return 0

        finally:
            conn.close()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "LTE/NR scheduled KPI replay worker"
        )
    )

    parser.add_argument(
        "--csv",
        default=str(DEFAULT_CSV),
    )
    parser.add_argument(
        "--state-db",
        default=str(DEFAULT_STATE_DB),
    )
    parser.add_argument(
        "--kpi-db",
        default=str(DEFAULT_KPI_DB),
    )
    parser.add_argument(
        "--monitoring-db",
        default=str(DEFAULT_MONITORING_DB),
    )
    parser.add_argument(
        "--model-version",
        default="v1",
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
    )

    args = parser.parse_args()

    try:
        return run(args)
    except Exception as error:
        print(
            f"REPLAY FAILED: {error}",
            file=sys.stderr,
            flush=True,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
