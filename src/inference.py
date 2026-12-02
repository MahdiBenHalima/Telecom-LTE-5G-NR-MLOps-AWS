
from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from src.feature_engineering import build_features
from src.api.champion_loader import load_champion_model


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_DIR = PROJECT_ROOT / "configs"

KEYS = ["base_station", "sector", "timestamp"]

CONFIG_PATHS = {
    "LTE": CONFIG_DIR / "lte_selected_features.json",
    "NR": CONFIG_DIR / "nr_selected_features.json",
}


# ============================================================
# 2. CONFIGURATION DES FEATURES
# ============================================================

@lru_cache(maxsize=2)
def get_selected_features(technology):
    technology = str(technology).upper()

    if technology not in ("LTE", "NR"):
        raise ValueError(
            "Technology doit etre 'LTE' ou 'NR'"
        )

    config_path = CONFIG_PATHS[technology]

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration introuvable : {config_path}"
        )

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:
        config = json.load(file)

    features = config["features"]

    if (
        not isinstance(features, list)
        or not features
        or not all(
            isinstance(feature, str)
            and feature
            for feature in features
        )
    ):
        raise ValueError(
            "Configuration des features invalide"
        )

    if len(features) != len(set(features)):
        raise ValueError(
            "Features dupliquees"
        )

    return tuple(features)


# ============================================================
# 3. CHARGEMENT DYNAMIQUE DU CHAMPION
# ============================================================

def get_champion_bundle(technology):
    technology = str(technology).upper()

    if technology not in ("LTE", "NR"):
        raise ValueError(
            "Technology doit etre 'LTE' ou 'NR'"
        )

    # IMPORTANT :
    # Aucun lru_cache ici.
    #
    # champion_loader.py gere deja :
    # - le cache du modele
    # - la verification periodique S3
    # - le remplacement atomique
    # - le fallback sur le dernier modele charge

    bundle = load_champion_model(
        technology.lower()
    )

    model = bundle["model"]
    version = bundle["version"]

    features = list(
        get_selected_features(technology)
    )

    # Verifier la compatibilite avec le modele.
    if hasattr(model, "feature_names_in_"):
        model_features = list(
            model.feature_names_in_
        )

        if model_features != features:
            raise ValueError(
                "L'ordre des features ne correspond "
                "pas au modele Champion.\n"
                f"Modele : {model_features}\n"
                f"Configuration : {features}"
            )

    elif hasattr(model, "n_features_in_"):
        if model.n_features_in_ != len(features):
            raise ValueError(
                "Nombre de features incompatible "
                "avec le modele Champion"
            )

    return {
        "model": model,
        "features": features,
        "version": version,
        "technology": technology,
    }


# ============================================================
# 4. INTERFACE COMPATIBLE AVEC FASTAPI
# ============================================================

def load_model_and_features(technology):
    bundle = get_champion_bundle(technology)

    return (
        bundle["model"],
        bundle["features"],
    )


# ============================================================
# 5. PREDICTION RB UTILIZATION A T+15 MINUTES
# ============================================================

def predict_rb(
    technology,
    df,
    features_already_built=False,
):
    """
    Predit la charge RB a t+15 minutes.

    Utilise le Champion actif charge depuis S3.
    Le cache et le rafraichissement sont geres
    par champion_loader.py.
    """

    technology = str(technology).upper()

    bundle = get_champion_bundle(technology)

    model = bundle["model"]
    selected_features = bundle["features"]
    model_version = bundle["version"]

    if df.empty:
        raise ValueError(
            "Le DataFrame est vide"
        )

    # --------------------------------------------------------
    # Preparation des donnees
    # --------------------------------------------------------

    if features_already_built:
        data = df.copy()
    else:
        data = build_features(df)

    missing_keys = [
        col
        for col in KEYS
        if col not in data.columns
    ]

    if missing_keys:
        raise ValueError(
            f"Identifiants manquants : {missing_keys}"
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        utc=True,
        errors="raise",
    )

    if data["timestamp"].isna().any():
        raise ValueError(
            "Timestamps manquants"
        )

    if data.duplicated(KEYS).any():
        raise ValueError(
            "Doublons station/secteur/timestamp"
        )

    missing_features = [
        feature
        for feature in selected_features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Features manquantes : {missing_features}"
        )

    # --------------------------------------------------------
    # Features dans l'ordre exact du modele
    # --------------------------------------------------------

    X = data[selected_features].copy()

    for col in selected_features:
        X[col] = pd.to_numeric(
            X[col],
            errors="raise",
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # --------------------------------------------------------
    # Controle de qualite
    # --------------------------------------------------------

    missing_feature_count = X.isna().sum(
        axis=1
    )

    complete_history = (
        missing_feature_count == 0
    )

    if "rb_utilization" in selected_features:
        if X["rb_utilization"].isna().any():
            raise ValueError(
                "rb_utilization manquant : "
                "impossible de predire"
            )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    raw_predictions = np.asarray(
        model.predict(X),
        dtype=float,
    ).reshape(-1)

    if len(raw_predictions) != len(data):
        raise ValueError(
            "Nombre de predictions incompatible"
        )

    if not np.isfinite(
        raw_predictions
    ).all():
        raise ValueError(
            "Predictions non finies detectees"
        )

    # --------------------------------------------------------
    # Bornes physiques : 0 a 100 %
    # --------------------------------------------------------

    predictions = np.clip(
        raw_predictions,
        0.0,
        100.0,
    )

    was_clipped = (
        raw_predictions != predictions
    )

    # --------------------------------------------------------
    # Construction du resultat
    # --------------------------------------------------------

    results = data[KEYS].copy()

    results["technology"] = technology

    results["prediction_timestamp"] = (
        results["timestamp"]
        + pd.Timedelta(minutes=15)
    )

    results["raw_predicted_rb"] = (
        raw_predictions
    )

    results["predicted_rb_utilization"] = (
        predictions
    )

    results["was_clipped"] = was_clipped

    results["missing_feature_count"] = (
        missing_feature_count.to_numpy()
    )

    results["complete_history"] = (
        complete_history.to_numpy()
    )

    # Version du modele reellement utilise
    results["model_version"] = model_version

    # --------------------------------------------------------
    # Ordre final des colonnes
    # --------------------------------------------------------

    results = results[
        [
            "technology",
            "base_station",
            "sector",
            "timestamp",
            "prediction_timestamp",
            "raw_predicted_rb",
            "predicted_rb_utilization",
            "was_clipped",
            "missing_feature_count",
            "complete_history",
            "model_version",
        ]
    ]

    return results.reset_index(
        drop=True
    )
