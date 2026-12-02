
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


# ============================================================
# 1. IMPORT DU FEATURE ENGINEERING EXISTANT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.feature_engineering import build_features, build_target
except ModuleNotFoundError:
    from feature_engineering import build_features, build_target


# ============================================================
# 2. FEATURES DES MODELES FINAUX
# ============================================================

FEATURES = {
    "lte": [
        "rb_utilization",
        "rb_vs_mean_4",
        "hour",
        "rrc_users",
        "rb_rolling_mean_12",
        "rb_lag_96",
        "rb_rolling_mean_4",
        "day_of_week",
        "hour_sin",
        "rb_lag_48",
    ],
    "nr": [
        "rb_utilization",
        "rb_lag_672",
        "rb_rolling_mean_4",
        "hour",
        "rb_rolling_mean_12",
        "rb_lag_96",
        "rb_lag_1",
    ],
}

TARGET = "target_rb_t15"

KEYS = ["base_station", "sector", "timestamp"]

HORIZON = pd.Timedelta(minutes=15)


# ============================================================
# 3. FRONTIERES HISTORIQUES
# ============================================================

# Ces dates reproduisent notre experience SageMaker validee.
# Le jeu de test historique reste exclu.

SPLITS = {
    "lte": {
        "train_end": "2025-04-17 07:45:00",
        "validation_start": "2025-04-17 08:15:00",
        "validation_end": "2025-04-26 09:30:00",
    },
    "nr": {
        "train_end": "2025-04-17 07:15:00",
        "validation_start": "2025-04-17 07:45:00",
        "validation_end": "2025-04-26 09:15:00",
    },
}


# ============================================================
# 4. FONCTIONS UTILITAIRES
# ============================================================


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def to_utc_timestamp(value):
    """Convertit une date en timestamp UTC."""
    return pd.to_datetime(value, utc=True)


def get_historical_boundaries(technology):
    """Retourne les frontieres historiques LTE ou NR."""

    split = SPLITS[technology]

    return {
        "train_end": to_utc_timestamp(split["train_end"]),
        "validation_start": to_utc_timestamp(
            split["validation_start"]
        ),
        "validation_end": to_utc_timestamp(
            split["validation_end"]
        ),
    }


def get_dynamic_boundaries(df, train_ratio):
    """
    Calcule un decoupage chronologique dynamique.

    Le ratio est applique aux timestamps distincts,
    et non au nombre total de lignes.

    Cela evite de repartir un meme instant
    entre entrainement et validation.
    """

    if not 0 < train_ratio < 1:
        raise ValueError(
            "train_ratio must be between 0 and 1"
        )

    timestamps = (
        df["timestamp"]
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    n_timestamps = len(timestamps)

    if n_timestamps < 3:
        raise ValueError(
            "Not enough timestamps for chronological split"
        )

    split_index = int(n_timestamps * train_ratio)

    if split_index <= 0 or split_index >= n_timestamps:
        raise ValueError(
            "Invalid chronological split index"
        )

    # Dernier instant autorise pour les features train.
    train_end = timestamps.iloc[split_index - 1]

    # Premier instant de validation.
    validation_start = timestamps.iloc[split_index]

    # Dernier instant disponible dans le lot.
    validation_end = timestamps.iloc[-1]

    return {
        "train_end": train_end,
        "validation_start": validation_start,
        "validation_end": validation_end,
    }


# ============================================================
# 5. PREPARATION DES DONNEES
# ============================================================

def prepare_data(
    technology,
    input_file,
    output_dir,
    split_mode="historical",
    train_ratio=0.8,
):

    technology = technology.lower()
    split_mode = split_mode.lower()

    if technology not in FEATURES:
        raise ValueError(
            f"Unsupported technology: {technology}"
        )

    if split_mode not in ["historical", "dynamic"]:
        raise ValueError(
            f"Unsupported split mode: {split_mode}"
        )

    input_file = Path(input_file)
    output_dir = Path(output_dir)

    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print(f"PREPARING {technology.upper()} DATASET")
    print(f"SPLIT MODE: {split_mode}")
    print("=" * 60)

    # --------------------------------------------------------
    # A. CHARGEMENT
    # --------------------------------------------------------

    df = pd.read_csv(input_file)

    raw_rows = len(df)

    print(f"Raw rows: {raw_rows}")

    raw_required = [
        "base_station",
        "sector",
        "timestamp",
        "rb_utilization",
    ]

    if technology == "lte":
        raw_required.append("rrc_users")

    missing = [
        col
        for col in raw_required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing raw columns: {missing}"
        )

    # --------------------------------------------------------
    # B. FEATURE ENGINEERING
    # --------------------------------------------------------

    print("Building features...")

    df = build_features(df)

    print("Building target t+15...")

    df = build_target(df)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
    )

    # --------------------------------------------------------
    # C. VERIFICATION DES COLONNES
    # --------------------------------------------------------

    columns = FEATURES[technology] + [TARGET]

    missing_features = [
        col
        for col in columns
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model columns: {missing_features}"
        )

    # --------------------------------------------------------
    # D. SUPPRESSION DES CIBLES INCONNUES
    # --------------------------------------------------------

    before = len(df)

    df = df.dropna(
        subset=[TARGET]
    ).copy()

    removed_targets = before - len(df)

    print(
        f"Rows without target removed: {removed_targets}"
    )

    # Les NaN des features sont conserves.
    # XGBoost peut gerer les valeurs manquantes.

    # --------------------------------------------------------
    # E. TRI CHRONOLOGIQUE
    # --------------------------------------------------------

    df = df.sort_values(
        ["timestamp", "base_station", "sector"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No observations with known targets"
        )

    # --------------------------------------------------------
    # F. CALCUL DES FRONTIERES
    # --------------------------------------------------------

    if split_mode == "historical":

        boundaries = get_historical_boundaries(
            technology
        )

    else:

        boundaries = get_dynamic_boundaries(
            df=df,
            train_ratio=train_ratio,
        )

    train_end = boundaries["train_end"]

    validation_start = boundaries["validation_start"]

    validation_end = boundaries["validation_end"]

    print("\nChronological boundaries:")
    print("Train end:", train_end)
    print("Validation start:", validation_start)
    print("Validation end:", validation_end)

    if not (
        train_end < validation_start <= validation_end
    ):
        raise ValueError(
            "Invalid chronological boundaries"
        )

    # --------------------------------------------------------
    # G. TIMESTAMP DE LA CIBLE
    # --------------------------------------------------------

    # Notre cible correspond a RB utilization a t+15 min.

    target_timestamp = (
        df["timestamp"] + HORIZON
    )

    # --------------------------------------------------------
    # H. DATASET D'ENTRAINEMENT
    # --------------------------------------------------------

    train_mask = (
        (df["timestamp"] <= train_end)
        & (target_timestamp <= train_end)
    )

    train_df = df.loc[
        train_mask
    ].copy()

    # --------------------------------------------------------
    # I. DATASET DE VALIDATION
    # --------------------------------------------------------

    validation_mask = (
        (df["timestamp"] >= validation_start)
        & (target_timestamp <= validation_end)
    )

    eval_df = df.loc[
        validation_mask
    ].copy()

    # --------------------------------------------------------
    # J. CONTROLES CHRONOLOGIQUES
    # --------------------------------------------------------

    if train_df.empty:
        raise ValueError(
            "Training dataset is empty"
        )

    if eval_df.empty:
        raise ValueError(
            "Validation dataset is empty"
        )

    train_last_target = (
        train_df["timestamp"] + HORIZON
    ).max()

    validation_first_feature = (
        eval_df["timestamp"].min()
    )

    if not (
        train_last_target < validation_first_feature
    ):
        raise ValueError(
            "Target leakage between train and validation"
        )

    if train_df[TARGET].isna().any():
        raise ValueError(
            "Missing targets in training"
        )

    if eval_df[TARGET].isna().any():
        raise ValueError(
            "Missing targets in validation"
        )

    # --------------------------------------------------------
    # K. SAUVEGARDE DES DATASETS
    # --------------------------------------------------------

    train_file = output_dir / "train.csv"

    eval_file = output_dir / "evaluation.csv"

    train_df[columns].to_csv(
        train_file,
        index=False,
    )

    eval_df[columns].to_csv(
        eval_file,
        index=False,
    )

    # --------------------------------------------------------
    # L. STATISTIQUES DES VALEURS MANQUANTES
    # --------------------------------------------------------

    missing_train = (
        train_df[FEATURES[technology]]
        .isna()
        .sum()
        .astype(int)
        .to_dict()
    )

    missing_eval = (
        eval_df[FEATURES[technology]]
        .isna()
        .sum()
        .astype(int)
        .to_dict()
    )

    # --------------------------------------------------------
    # M. RAPPORT DE PREPARATION
    # --------------------------------------------------------

    summary = {
        "input_sha256": sha256_file(input_file),
        "train_sha256": sha256_file(train_file),
        "evaluation_sha256": sha256_file(eval_file),
        "technology": technology.upper(),
        "split_method": (
            "fixed_chronological"
            if split_mode == "historical"
            else "dynamic_chronological"
        ),
        "train_ratio_requested": (
            train_ratio
            if split_mode == "dynamic"
            else None
        ),
        "raw_rows": raw_rows,
        "rows_without_target_removed": removed_targets,
        "train_rows": len(train_df),
        "evaluation_rows": len(eval_df),
        "train_start": str(
            train_df["timestamp"].min()
        ),
        "train_end": str(
            train_df["timestamp"].max()
        ),
        "evaluation_start": str(
            eval_df["timestamp"].min()
        ),
        "evaluation_end": str(
            eval_df["timestamp"].max()
        ),
        "train_target_end": str(
            train_last_target
        ),
        "evaluation_target_end": str(
            (
                eval_df["timestamp"] + HORIZON
            ).max()
        ),
        "split_boundaries": {
            "train_end": str(train_end),
            "validation_start": str(validation_start),
            "validation_end": str(validation_end),
        },
        "n_features": len(
            FEATURES[technology]
        ),
        "features": FEATURES[technology],
        "missing_train": missing_train,
        "missing_evaluation": missing_eval,
        "target": TARGET,
        "status": "prepared_not_trained",
    }

    summary_file = (
        output_dir / "summary.json"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # N. AFFICHAGE
    # --------------------------------------------------------

    print("\nPREPARATION COMPLETED")
    print("-" * 60)

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\nGenerated files:")
    print(train_file)
    print(eval_file)
    print(summary_file)

    return summary


# ============================================================
# 6. EXECUTION EN LIGNE DE COMMANDE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Prepare LTE/NR datasets for "
            "SageMaker training and evaluation"
        )
    )

    parser.add_argument(
        "--technology",
        choices=["lte", "nr"],
        required=True,
    )

    parser.add_argument(
        "--input-file",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--split-mode",
        choices=["historical", "dynamic"],
        default="historical",
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
    )

    args = parser.parse_args()

    prepare_data(
        technology=args.technology,
        input_file=args.input_file,
        output_dir=args.output_dir,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
    )
