
from pathlib import Path
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "monitoring.db"


def get_connection(db_path=DB_PATH):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def initialize_database(db_path=DB_PATH):
    with closing(get_connection(db_path)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                technology TEXT NOT NULL,
                base_station TEXT NOT NULL,
                sector TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                prediction_timestamp TEXT NOT NULL,
                predicted_rb REAL NOT NULL,
                raw_predicted_rb REAL NOT NULL,
                model_version TEXT NOT NULL,
                was_clipped INTEGER NOT NULL,
                missing_feature_count INTEGER NOT NULL,
                complete_history INTEGER NOT NULL,
                actual_rb REAL,
                absolute_error REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                evaluated_at TEXT,

                UNIQUE (
                    technology,
                    base_station,
                    sector,
                    prediction_timestamp,
                    model_version
                )
            )
        """)

        # Migration automatique des anciennes bases SQLite.
        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(predictions)"
            )
        }

        if "evaluated_at" not in columns:
            conn.execute(
                "ALTER TABLE predictions "
                "ADD COLUMN evaluated_at TEXT"
            )


def save_predictions(predictions, db_path=DB_PATH):
    required = [
        "technology",
        "base_station",
        "sector",
        "timestamp",
        "prediction_timestamp",
        "predicted_rb_utilization",
        "raw_predicted_rb",
        "model_version",
        "was_clipped",
        "missing_feature_count",
        "complete_history",
    ]

    missing = [
        c for c in required
        if c not in predictions.columns
    ]

    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    initialize_database(db_path)

    data = predictions[required].copy()

    for col in ["timestamp", "prediction_timestamp"]:
        data[col] = pd.to_datetime(
            data[col], utc=True
        ).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    data = data.rename(
        columns={
            "predicted_rb_utilization": "predicted_rb"
        }
    )

    data["sector"] = data["sector"].astype(str)
    data["was_clipped"] = data["was_clipped"].astype(int)
    data["complete_history"] = (
        data["complete_history"].astype(int)
    )

    columns = [
        "technology",
        "base_station",
        "sector",
        "timestamp",
        "prediction_timestamp",
        "predicted_rb",
        "raw_predicted_rb",
        "model_version",
        "was_clipped",
        "missing_feature_count",
        "complete_history",
    ]

    placeholders = ",".join(["?"] * len(columns))
    column_names = ",".join(columns)

    sql = f"""
        INSERT OR IGNORE INTO predictions
        ({column_names})
        VALUES ({placeholders})
    """

    with closing(get_connection(db_path)) as conn, conn:
        before = conn.total_changes

        conn.executemany(
            sql,
            data[columns].itertuples(
                index=False,
                name=None
            )
        )

        inserted = conn.total_changes - before

    return inserted


def attach_actual_values(
    actual_data,
    technology,
    db_path=DB_PATH
):
    """
    Associe les valeurs réelles aux prédictions existantes.

    N'ajoute pas de nouvelles prédictions.

    Enregistre evaluated_at lors de la première
    évaluation d'une prédiction.
    """

    required = [
        "base_station",
        "sector",
        "timestamp",
        "rb_utilization",
    ]

    missing = [
        c for c in required
        if c not in actual_data.columns
    ]

    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    data = actual_data[required].copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], utc=True
    ).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    data["sector"] = data["sector"].astype(str)

    data["rb_utilization"] = pd.to_numeric(
        data["rb_utilization"],
        errors="raise"
    )

    if not np.isfinite(
        data["rb_utilization"]
    ).all():
        raise ValueError(
            "Valeurs RB réelles invalides"
        )

    if not data[
        "rb_utilization"
    ].between(0, 100).all():
        raise ValueError(
            "Valeurs RB hors intervalle 0-100"
        )

    if data.duplicated(
        ["base_station", "sector", "timestamp"]
    ).any():
        raise ValueError(
            "Doublons dans les mesures réelles"
        )

    initialize_database(db_path)

    # Enregistrer la valeur réelle, l'erreur absolue
    # et la date de première évaluation.
    sql = """
        UPDATE predictions
        SET
            actual_rb = ?,
            absolute_error = ABS(predicted_rb - ?),
            evaluated_at = CURRENT_TIMESTAMP
        WHERE technology = ?
          AND base_station = ?
          AND sector = ?
          AND prediction_timestamp = ?
          AND actual_rb IS NULL
    """

    rows = [
        (
            float(row.rb_utilization),
            float(row.rb_utilization),
            technology.upper(),
            str(row.base_station),
            str(row.sector),
            row.timestamp
        )
        for row in data.itertuples(index=False)
    ]

    with closing(get_connection(db_path)) as conn, conn:
        before = conn.total_changes

        conn.executemany(sql, rows)

        updated = conn.total_changes - before

    return updated


def get_monitoring_summary(db_path=DB_PATH):
    initialize_database(db_path)

    query = """
        SELECT
            technology,
            model_version,
            COUNT(*) AS total_predictions,
            COUNT(actual_rb) AS evaluated_predictions,
            AVG(absolute_error) AS mae,
            SUM(
                CASE
                    WHEN actual_rb >= 60
                    THEN 1
                    ELSE 0
                END
            ) AS high_load_count,
            AVG(
                CASE
                    WHEN actual_rb >= 60
                    THEN absolute_error
                END
            ) AS high_load_mae
        FROM predictions
        GROUP BY technology, model_version
        ORDER BY technology, model_version
    """

    with closing(get_connection(db_path)) as conn:
        return pd.read_sql_query(query, conn)
