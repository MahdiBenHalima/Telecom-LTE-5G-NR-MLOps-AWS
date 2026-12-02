import numpy as np
import pandas as pd
import pytest

from src import inference
from src.sagemaker.simulation_promotion import passes_thresholds


@pytest.mark.parametrize("technology, output, expected", [("LTE", -1, 0), ("NR", 101, 100)])
def test_forecast_contract_without_cloud(monkeypatch, technology, output, expected):
    features = inference.get_selected_features(technology)

    class DemoModel:
        def predict(self, values):
            assert list(values.columns) == list(features)
            return np.full(len(values), output, dtype=float)

    monkeypatch.setattr(inference, "get_champion_bundle", lambda _: {
        "model": DemoModel(), "features": list(features), "version": "v1",
    })
    timestamp = pd.Timestamp("2025-04-26T10:00:00Z")
    frame = pd.DataFrame([{
        "base_station": "synthetic", "sector": "1", "timestamp": timestamp,
        **dict.fromkeys(features, 50.0),
    }])
    actual = inference.predict_rb(technology, frame, features_already_built=True).iloc[0]
    assert actual["predicted_rb_utilization"] == expected
    assert actual["prediction_timestamp"] == timestamp + pd.Timedelta(minutes=15)
    assert actual["model_version"] == "v1"


@pytest.mark.parametrize("coverage, mae, rmse, eligible", [
    (0.95, 9.5, 10, True),
    (0.94, 9.5, 10, False),
    (0.95, 10.1, 10, False),
    (0.95, 9.5, 10.1, False),
])
def test_promotion_requires_all_quality_gates(coverage, mae, rmse, eligible):
    report = {
        "retained_fraction": coverage,
        "models": {
            "champion": {"metrics": {"mae": 10, "rmse": 10}},
            "challenger": {"metrics": {"mae": mae, "rmse": rmse}},
        },
    }
    assert passes_thresholds(report) == eligible
