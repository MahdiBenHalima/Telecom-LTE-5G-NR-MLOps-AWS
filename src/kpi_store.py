
from pathlib import Path
import sqlite3
import math

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

KPI_DB = PROJECT_ROOT / "data" / "kpi_history.db"


def get_kpi_connection(db_path=KPI_DB):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def initialize_kpi_database(db_path=KPI_DB):

    with get_kpi_connection(db_path) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS kpi_history (
                technology TEXT NOT NULL,
                base_station TEXT NOT NULL,
                sector TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                rb_utilization REAL NOT NULL,
                rrc_users REAL,

                PRIMARY KEY (
                    technology,
                    base_station,
                    sector,
                    timestamp
                )
            )
        """)

        # Migration des anciennes bases SQLite
        columns = [
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(kpi_history)"
            ).fetchall()
        ]

        if "rrc_users" not in columns:
            conn.execute(
                "ALTER TABLE kpi_history "
                "ADD COLUMN rrc_users REAL"
            )


def save_kpi(
    technology,
    base_station,
    sector,
    timestamp,
    rb_utilization,
    rrc_users=None,
    db_path=KPI_DB
):

    if technology not in ("LTE", "NR"):
        raise ValueError("Technology must be LTE or NR")

    value = float(rb_utilization)

    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(
            "RB utilization must be between 0 and 100"
        )

    if rrc_users is not None:
        rrc_users = float(rrc_users)

        if not math.isfinite(rrc_users) or rrc_users < 0:
            raise ValueError(
                "rrc_users must be a non-negative finite number"
            )

    ts = pd.Timestamp(timestamp)

    if ts.tzinfo is None:
        raise ValueError(
            "Timestamp must contain a timezone"
        )

    ts = ts.tz_convert("UTC")

    timestamp_str = ts.strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )

    initialize_kpi_database(db_path)

    with get_kpi_connection(db_path) as conn:

        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO kpi_history (
                technology,
                base_station,
                sector,
                timestamp,
                rb_utilization,
                rrc_users
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                technology,
                str(base_station),
                str(sector),
                timestamp_str,
                value,
                rrc_users
            )
        )

        return cursor.rowcount


def get_kpi_history(
    technology,
    base_station,
    sector,
    until_timestamp,
    db_path=KPI_DB
):

    ts = pd.Timestamp(until_timestamp)

    if ts.tzinfo is None:
        raise ValueError(
            "Timestamp must contain a timezone"
        )

    ts = ts.tz_convert("UTC")

    until_str = ts.strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )

    initialize_kpi_database(db_path)

    with get_kpi_connection(db_path) as conn:

        df = pd.read_sql_query(
            """
            SELECT
                base_station,
                sector,
                timestamp,
                rb_utilization,
                rrc_users
            FROM kpi_history
            WHERE technology = ?
              AND base_station = ?
              AND sector = ?
              AND timestamp <= ?
            ORDER BY timestamp
            """,
            conn,
            params=(
                technology,
                str(base_station),
                str(sector),
                until_str
            )
        )

    if not df.empty:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            utc=True
        )

    return df
