
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.cloud

from src.inference import (
    load_model_and_features,
    predict_rb
)


@pytest.mark.parametrize("technology", ["LTE", "NR"])
def test_model_loading(technology):
    """Verifier le chargement des modeles et features."""

    model, features = load_model_and_features(technology)

    assert model is not None
    assert len(features) > 0
    assert all(isinstance(f, str) for f in features)


@pytest.mark.parametrize("technology", ["LTE", "NR"])
def test_model_prediction(technology):
    """Verifier une prediction avec les vraies features."""

    _, selected_features = load_model_and_features(technology)

    row = {
        "base_station": "Site Test",
        "sector": "1",
        "timestamp": pd.Timestamp(
            "2025-04-26T10:00:00Z"
        )
    }

    # Entrees synthetiques uniquement pour tester
    # le fonctionnement technique de l'inference.
    for feature in selected_features:
        row[feature] = 50.0

    df = pd.DataFrame([row])

    result = predict_rb(
        technology=technology,
        df=df,
        features_already_built=True
    )

    assert len(result) == 1

    prediction = float(
        result.iloc[0]["predicted_rb_utilization"]
    )

    assert np.isfinite(prediction)

    assert 0 <= prediction <= 100


@pytest.mark.parametrize("technology", ["LTE", "NR"])
def test_prediction_timestamp(technology):
    """La prediction doit correspondre a t+15 minutes."""

    _, selected_features = load_model_and_features(technology)

    row = {
        "base_station": "Site Test",
        "sector": "1",
        "timestamp": pd.Timestamp(
            "2025-04-26T10:00:00Z"
        )
    }

    for feature in selected_features:
        row[feature] = 50.0

    result = predict_rb(
        technology=technology,
        df=pd.DataFrame([row]),
        features_already_built=True
    )

    prediction_time = pd.Timestamp(
        result.iloc[0]["prediction_timestamp"]
    )

    expected_time = pd.Timestamp(
        "2025-04-26T10:15:00Z"
    )

    assert prediction_time == expected_time
