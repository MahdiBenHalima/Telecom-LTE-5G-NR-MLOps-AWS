import argparse
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from src.feature_engineering import build_features
from src.inference import load_model_and_features, predict_rb
from src.kpi_store import (
    initialize_kpi_database,
    save_kpi,
    get_kpi_history,
)
from src.prediction_store import (
    initialize_database,
    save_predictions,
    attach_actual_values,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

# Local : <projet>/data
# Docker : chemin defini par SIMULATION_DATA_DIR
DATA = Path(
    os.environ.get(
        "SIMULATION_DATA_DIR",
        str(ROOT / "data"),
    )
).expanduser().resolve()

CSV_PATH = DATA / "aws_simulation_kpi.csv"

KPI_DB = DATA / "simulation_kpi.db"
MONITORING_DB = DATA / "simulation_monitoring.db"
STATE_DB = DATA / "simulation_state.db"

LOCK_FILE = DATA / "simulation.lock"

START = pd.Timestamp(os.environ["SIMULATION_START"])

TECHNOLOGIES = ("LTE", "NR")


# ============================================================
# VERROUILLAGE WINDOWS / LINUX
# ============================================================

@contextmanager
def simulation_lock():
    """
    Empeche deux processus de simulation
    de s'executer simultanement.
    """
    DATA.mkdir(parents=True, exist_ok=True)

    with open(LOCK_FILE, "a+b") as handle:
        handle.seek(0)

        if handle.read(1) == b"":
            handle.seek(0)
            handle.write(b"0")
            handle.flush()

        handle.seek(0)

        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(
                    handle.fileno(),
                    msvcrt.LK_NBLCK,
                    1,
                )
            except OSError as exc:
                raise RuntimeError(
                    "Simulation deja en cours"
                ) from exc

            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(
                    handle.fileno(),
                    msvcrt.LK_UNLCK,
                    1,
                )

        else:
            import fcntl

            try:
                fcntl.flock(
                    handle.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except BlockingIOError as exc:
                raise RuntimeError(
                    "Simulation deja en cours"
                ) from exc

            try:
                yield
            finally:
                fcntl.flock(
                    handle.fileno(),
                    fcntl.LOCK_UN,
                )


# ============================================================
# TIMESTAMPS UTC
# ============================================================

def utc_timestamp(value):
    ts = pd.Timestamp(value)

    if ts.tzinfo is None:
        raise ValueError(
            "Timestamp sans timezone"
        )

    return ts.tz_convert("UTC")


# ============================================================
# CHARGEMENT ET VALIDATION DU CSV
# ============================================================

def load_dataset(csv_path=None):
    if csv_path is None:
        csv_path = CSV_PATH

    df = pd.read_csv(csv_path)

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
            f"Colonnes CSV manquantes: {sorted(missing)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
    )

    df["sector"] = df["sector"].astype(str)

    df["technology"] = (
        df["technology"]
        .astype(str)
        .str.upper()
    )

    if not df["technology"].isin(TECHNOLOGIES).all():
        raise ValueError(
            "Technologie inconnue dans le CSV"
        )

    keys = [
        "technology",
        "base_station",
        "sector",
        "timestamp",
    ]

    if df.duplicated(keys).any():
        raise ValueError(
            "Doublons dans le CSV"
        )

    return (
        df.sort_values(keys)
        .reset_index(drop=True)
    )


# ============================================================
# ETAT PERSISTANT
# ============================================================

def initialize_state(db_path=None):
    if db_path is None:
        db_path = STATE_DB

    db_path = Path(db_path)
    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS simulation_progress (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                last_timestamp TEXT,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        conn.execute(
            """
            INSERT OR IGNORE INTO simulation_progress
            (id, last_timestamp)
            VALUES (1, NULL)
            """
        )


def get_last_timestamp(db_path=None):
    if db_path is None:
        db_path = STATE_DB

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT last_timestamp
            FROM simulation_progress
            WHERE id = 1
            """
        ).fetchone()

    if row is None or row[0] is None:
        return None

    return utc_timestamp(row[0])


def set_last_timestamp(timestamp, db_path=None):
    if db_path is None:
        db_path = STATE_DB

    timestamp = utc_timestamp(timestamp)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE simulation_progress
            SET last_timestamp = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = 1
            """,
            (timestamp.isoformat(),),
        )


# ============================================================
# INSERTION DES OBSERVATIONS
# ============================================================

def insert_observation(row):
    rrc_users = row["rrc_users"]

    if pd.isna(rrc_users):
        rrc_users = None

    return save_kpi(
        technology=row["technology"],
        base_station=row["base_station"],
        sector=row["sector"],
        timestamp=row["timestamp"],
        rb_utilization=row["rb_utilization"],
        rrc_users=rrc_users,
        db_path=KPI_DB,
    )


# ============================================================
# PRECHAUFFAGE HISTORIQUE
# ============================================================

def warmup(df):
    """
    Charge les observations anterieures a START.

    Aucune prediction n'est produite
    pendant le prechauffage.
    """
    historical = df[
        df["timestamp"] < START
    ]

    inserted = 0

    for _, row in historical.iterrows():
        inserted += insert_observation(row)

    return inserted


# ============================================================
# EVALUATION DES PREDICTIONS
# ============================================================

def evaluate_current_actuals(current):
    """
    Evalue les predictions precedentes lorsque
    les valeurs reelles deviennent disponibles.
    """
    updated = 0

    for technology in TECHNOLOGIES:
        subset = current[
            current["technology"] == technology
        ]

        if subset.empty:
            continue

        actuals = subset[
            [
                "base_station",
                "sector",
                "timestamp",
                "rb_utilization",
            ]
        ].copy()

        updated += attach_actual_values(
            actual_data=actuals,
            technology=technology,
            db_path=MONITORING_DB,
        )

    return updated


# ============================================================
# PREDICTION DEPUIS SQLITE
# ============================================================

def predict_current(df, timestamp):
    """
    Construit les features exclusivement depuis
    simulation_kpi.db.

    Les observations futures ne sont jamais
    utilisees pour l'inference.
    """
    saved = 0
    skipped = 0

    current_rows = df[
        df["timestamp"] == timestamp
    ].copy()

    for technology in TECHNOLOGIES:
        _, features = load_model_and_features(
            technology
        )

        subset = current_rows[
            current_rows["technology"] == technology
        ]

        for _, row in subset.iterrows():
            history = get_kpi_history(
                technology=technology,
                base_station=row["base_station"],
                sector=row["sector"],
                until_timestamp=timestamp,
                db_path=KPI_DB,
            )

            if history.empty:
                skipped += 1
                continue

            featured = build_features(history)

            current = featured[
                featured["timestamp"] == timestamp
            ].copy()

            if current.empty:
                skipped += 1
                continue

            missing_features = [
                feature
                for feature in features
                if feature not in current.columns
            ]

            if missing_features:
                raise ValueError(
                    f"Features absentes pour {technology}: "
                    f"{missing_features}"
                )

            valid = current[
                current[features].notna().all(axis=1)
            ].copy()

            if valid.empty:
                skipped += 1
                continue

            result = predict_rb(
                technology=technology,
                df=valid,
                features_already_built=True,
            )

            saved += save_predictions(
                predictions=result,
                db_path=MONITORING_DB,
            )

    return saved, skipped


# ============================================================
# EXECUTION D'UN CYCLE
# ============================================================

def replay_timestamps(df):
    """Source timestamps at regular 15-minute intervals, starting at START."""
    timestamps = sorted(pd.Timestamp(ts) for ts in df["timestamp"].unique() if ts >= START)
    if not timestamps:
        raise ValueError("Aucun timestamp disponible pour le rejeu")
    step = pd.Timedelta(minutes=15)
    if timestamps[0] != START:
        raise ValueError("Le premier timestamp du rejeu doit correspondre a START")
    for previous, following in zip(timestamps, timestamps[1:]):
        if following - previous != step:
            raise ValueError("Les timestamps de rejeu doivent etre espaces de 15 minutes")
    return timestamps


def next_cycle_index(last):
    """Resume from the last committed virtual timestamp (compatible with V1)."""
    if last is None:
        return 0
    elapsed = utc_timestamp(last) - START
    step = pd.Timedelta(minutes=15)
    if elapsed < pd.Timedelta(0) or elapsed % step != pd.Timedelta(0):
        raise ValueError(f"Timestamp de progression incompatible: {last}")
    return int(elapsed // step) + 1


def run_cycle(df):
    initialize_state()
    initialize_kpi_database(KPI_DB)
    initialize_database(MONITORING_DB)

    sources = replay_timestamps(df)
    last = get_last_timestamp()
    index = next_cycle_index(last)

    if last is None:
        print("INITIALIZING HISTORICAL WARMUP")
        print("WARMUP INSERTED:", warmup(df))

    source_timestamp = sources[index % len(sources)]
    virtual_timestamp = START + index * pd.Timedelta(minutes=15)
    replay_round = index // len(sources)

    # The source rows are copied; the original CSV and its dates stay unchanged.
    current = df.loc[df["timestamp"] == source_timestamp].copy()
    current["source_timestamp"] = current["timestamp"]
    current["timestamp"] = virtual_timestamp

    print("REPLAY CYCLE INDEX:", index)
    print("REPLAY ROUND:", replay_round)
    print("SOURCE TIMESTAMP:", source_timestamp)
    print("SIMULATION TIMESTAMP:", virtual_timestamp)

    inserted = sum(insert_observation(row) for _, row in current.iterrows())
    evaluated = evaluate_current_actuals(current)
    saved, skipped = predict_current(current, virtual_timestamp)

    # Only advance the cursor after the current cycle has completed.
    # Existing SQLite uniqueness constraints make retries idempotent.
    set_last_timestamp(virtual_timestamp)

    print("OBSERVATIONS INSERTED:", inserted)
    print("PREDICTIONS EVALUATED:", evaluated)
    print("PREDICTIONS SAVED:", saved)
    print("PREDICTIONS SKIPPED:", skipped)
    print("CYCLE COMPLETED")
    return True


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Simulation progressive LTE/NR "
            "avec bases SQLite isolees"
        )
    )

    parser.add_argument(
        "--cycles",
        type=int,
        default=1,
        help="Nombre de cycles a executer",
    )

    args = parser.parse_args()

    if args.cycles < 1:
        raise ValueError(
            "--cycles doit etre >= 1"
        )

    with simulation_lock():
        df = load_dataset()

        for _ in range(args.cycles):
            completed = run_cycle(df)

            if not completed:
                break


if __name__ == "__main__":
    main()
