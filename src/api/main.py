
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.api.schemas import (
    PredictionRequest,
    ActualValueRequest,
    RawPredictionRequest,
)

from src.inference import (
    load_model_and_features,
    predict_rb,
)

from src.prediction_store import (
    initialize_database,
    save_predictions,
    attach_actual_values,
    get_monitoring_summary,
)

from src.kpi_store import (
    save_kpi,
    get_kpi_history,
)

from src.feature_engineering import build_features

from src.api.champion_loader import (
    load_champion_model,
    get_loaded_champions,
)


app = FastAPI(
    title="Radio Load Forecasting API",
    description="Prediction de la charge radio LTE/NR a t+15 minutes",
    version="0.1.0",
)


# ============================================================
# CONFIGURATION DES BASES DE DONNEES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MONITORING_DB = (
    PROJECT_ROOT / "data" / "multi_stream_monitoring_v2.db"
)

DEFAULT_KPI_DB = (
    PROJECT_ROOT / "data" / "multi_kpi_stream_v2.db"
)

API_DB = Path(
    os.environ.get(
        "MONITORING_DB_PATH",
        str(DEFAULT_MONITORING_DB),
    )
)

RAW_KPI_DB = Path(
    os.environ.get(
        "KPI_DB_PATH",
        str(DEFAULT_KPI_DB),
    )
)

initialize_database(db_path=API_DB)


# ============================================================
# ENDPOINT 1 : ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "project": "Radio Load Forecasting MLOps",
        "status": "running",
        "technologies": ["LTE", "NR"],
    }


# ============================================================
# ENDPOINT 2 : HEALTH
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "radio-load-api",
    }


# ============================================================
# ENDPOINT 3 : PREDICTION AVEC FEATURES DEJA CALCULEES
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        _, selected_features = load_model_and_features(
            request.technology
        )

        missing_columns = [
            feature
            for feature in selected_features
            if feature not in request.features
        ]

        if missing_columns:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Features absentes",
                    "missing": missing_columns,
                },
            )

        row = {
            "base_station": request.base_station,
            "sector": request.sector,
            "timestamp": request.timestamp,
        }

        for feature in selected_features:
            row[feature] = request.features[feature]

        df = pd.DataFrame([row])

        result = predict_rb(
            technology=request.technology,
            df=df,
            features_already_built=True,
        )

        saved_count = save_predictions(
            predictions=result,
            db_path=API_DB,
        )

        prediction = result.iloc[0]

        return {
            "technology": request.technology,
            "base_station": request.base_station,
            "sector": request.sector,
            "timestamp": str(prediction["timestamp"]),
            "prediction_timestamp": str(
                prediction["prediction_timestamp"]
            ),
            "predicted_rb_utilization": float(
                prediction["predicted_rb_utilization"]
            ),
            "complete_history": bool(
                prediction["complete_history"]
            ),
            "missing_feature_count": int(
                prediction["missing_feature_count"]
            ),
            "model_version": str(
                prediction["model_version"]
            ),
            "saved_to_database": True,
            "new_record_created": bool(saved_count),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la prediction",
        ) from exc


# ============================================================
# ENDPOINT 4 : RECEVOIR LES VALEURS REELLES
# ============================================================

@app.post("/actuals")
def receive_actual(request: ActualValueRequest):
    actual_data = pd.DataFrame([
        {
            "base_station": request.base_station,
            "sector": request.sector,
            "timestamp": request.timestamp,
            "rb_utilization": request.rb_utilization,
        }
    ])

    try:
        updated_count = attach_actual_values(
            actual_data=actual_data,
            technology=request.technology,
            db_path=API_DB,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Erreur interne lors de l'enregistrement",
        ) from exc

    return {
        "technology": request.technology,
        "base_station": request.base_station,
        "sector": request.sector,
        "timestamp": request.timestamp.isoformat(),
        "actual_rb_utilization": request.rb_utilization,
        "updated_predictions": int(updated_count),
        "status": (
            "evaluated"
            if updated_count > 0
            else "no_matching_prediction"
        ),
    }


# ============================================================
# ENDPOINT 5 : MONITORING
# ============================================================

@app.get("/monitoring")
def get_monitoring():
    try:
        summary = get_monitoring_summary(
            db_path=API_DB
        )

        def convert_to_json(obj):
            if isinstance(obj, pd.DataFrame):
                return convert_to_json(
                    obj.to_dict(orient="records")
                )

            if isinstance(obj, pd.Series):
                return convert_to_json(obj.to_dict())

            if isinstance(obj, dict):
                return {
                    str(key): convert_to_json(value)
                    for key, value in obj.items()
                }

            if isinstance(obj, (list, tuple)):
                return [
                    convert_to_json(value)
                    for value in obj
                ]

            if isinstance(obj, np.ndarray):
                return convert_to_json(obj.tolist())

            if isinstance(obj, np.generic):
                return convert_to_json(obj.item())

            if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
                return str(obj)

            if isinstance(obj, float) and not np.isfinite(obj):
                return None

            return obj

        clean_summary = convert_to_json(summary)

        response = {
            "status": "ok",
            "database": "api_monitoring",
            "metrics": clean_summary,
        }

        json_content = json.loads(
            json.dumps(response, allow_nan=False)
        )

        return JSONResponse(content=json_content)

    except Exception as exc:
        print("MONITORING ERROR:", repr(exc))

        raise HTTPException(
            status_code=500,
            detail="Erreur interne du monitoring",
        ) from exc


# ============================================================
# ENDPOINT 6 : PREDICTION A PARTIR DES KPI BRUTS
# ============================================================

@app.post("/predict/raw")
def predict_from_raw(request: RawPredictionRequest):
    try:
        if (
            request.technology == "LTE"
            and request.rrc_users is None
        ):
            raise HTTPException(
                status_code=422,
                detail="rrc_users est obligatoire pour LTE",
            )

        inserted = save_kpi(
            technology=request.technology,
            base_station=request.base_station,
            sector=request.sector,
            timestamp=request.timestamp,
            rb_utilization=request.rb_utilization,
            rrc_users=request.rrc_users,
            db_path=RAW_KPI_DB,
        )

        if inserted == 0:
            existing = get_kpi_history(
                technology=request.technology,
                base_station=request.base_station,
                sector=request.sector,
                until_timestamp=request.timestamp,
                db_path=RAW_KPI_DB,
            )

            current_time = pd.Timestamp(
                request.timestamp
            ).tz_convert("UTC")

            current = existing[
                existing["timestamp"] == current_time
            ]

            if current.empty:
                raise HTTPException(
                    status_code=409,
                    detail="Mesure KPI existante introuvable",
                )

            stored = current.iloc[0]

            same_rb = (
                float(stored["rb_utilization"])
                == request.rb_utilization
            )

            same_rrc = (
                request.technology == "NR"
                or (
                    pd.notna(stored["rrc_users"])
                    and float(stored["rrc_users"])
                    == request.rrc_users
                )
            )

            if not (same_rb and same_rrc):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Mesure KPI deja enregistree "
                        "avec des valeurs differentes"
                    ),
                )

        history = get_kpi_history(
            technology=request.technology,
            base_station=request.base_station,
            sector=request.sector,
            until_timestamp=request.timestamp,
            db_path=RAW_KPI_DB,
        )

        featured = build_features(history)

        current_time = pd.Timestamp(
            request.timestamp
        ).tz_convert("UTC")

        current_row = featured[
            featured["timestamp"] == current_time
        ].copy()

        if current_row.empty:
            raise HTTPException(
                status_code=422,
                detail="Observation courante introuvable",
            )

        _, selected_features = load_model_and_features(
            request.technology
        )

        missing_columns = [
            feature
            for feature in selected_features
            if feature not in current_row.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Features non calculees",
                    "missing": missing_columns,
                },
            )

        if current_row[selected_features].isna().any(axis=None):
            missing = current_row[selected_features].columns[
                current_row[selected_features].isna().iloc[0]
            ].tolist()

            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Historique insuffisant",
                    "missing_features": missing,
                    "history_rows": len(history),
                },
            )

        result = predict_rb(
            technology=request.technology,
            df=current_row,
            features_already_built=True,
        )

        saved_count = save_predictions(
            predictions=result,
            db_path=API_DB,
        )

        prediction = result.iloc[0]

        return {
            "technology": request.technology,
            "base_station": request.base_station,
            "sector": request.sector,
            "timestamp": str(prediction["timestamp"]),
            "prediction_timestamp": str(
                prediction["prediction_timestamp"]
            ),
            "predicted_rb_utilization": float(
                prediction["predicted_rb_utilization"]
            ),
            "missing_feature_count": int(
                prediction["missing_feature_count"]
            ),
            "complete_history": bool(
                prediction["complete_history"]
            ),
            "new_prediction_saved": bool(saved_count),
            "model_version": str(
                prediction["model_version"]
            ),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la prediction brute",
        ) from exc


# ============================================================
# ENDPOINT 7 : MODEL STATUS
# ============================================================

@app.get("/models/status")
def models_status():
    """
    Affiche les versions des Champions
    effectivement charges en memoire.
    """
    results = {}

    for technology in ("lte", "nr"):
        try:
            bundle = load_champion_model(
                technology
            )

            results[technology.upper()] = {
                "status": "loaded",
                "version": bundle["version"],
                "sha256": bundle["sha256"],
            }

        except Exception:
            results[technology.upper()] = {
                "status": "error",
                "version": None,
            }

    return {
        "status": (
            "ok"
            if all(
                item["status"] == "loaded"
                for item in results.values()
            )
            else "degraded"
        ),
        "models": results,
    }
