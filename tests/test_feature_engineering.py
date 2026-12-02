
import numpy as np
import pandas as pd

from src.feature_engineering import build_features


def make_test_data():
    """Construire des KPI fictifs avec un intervalle de 15 min."""

    timestamps = pd.date_range(
        start="2025-04-26 10:00:00",
        periods=12,
        freq="15min",
        tz="UTC"
    )

    return pd.DataFrame({
        "base_station": ["Site Test"] * 12,
        "sector": ["1"] * 12,
        "timestamp": timestamps,
        "rb_utilization": [
            10, 20, 30, 40, 50, 60,
            70, 80, 90, 60, 40, 20
        ],
        "rrc_users": [
            5, 10, 15, 20, 25, 30,
            35, 40, 45, 30, 20, 10
        ]
    })


def test_rb_lag_1():
    """rb_lag_1 doit correspondre a la valeur precedente."""

    df = build_features(make_test_data())

    assert np.isnan(df.iloc[0]["rb_lag_1"])
    assert df.iloc[1]["rb_lag_1"] == 10
    assert df.iloc[2]["rb_lag_1"] == 20


def test_rolling_mean_4():
    """Verifier la moyenne glissante des quatre valeurs."""

    df = build_features(make_test_data())

    # A la 4e observation : (10+20+30+40)/4
    assert df.iloc[3]["rb_rolling_mean_4"] == 25.0


def test_rrc_users_preserved():
    """Le KPI original rrc_users doit etre conserve."""

    df = build_features(make_test_data())

    assert "rrc_users" in df.columns
    assert df.iloc[0]["rrc_users"] == 5
    assert df.iloc[5]["rrc_users"] == 30


def test_hour_and_day_of_week():
    """Verifier les variables calendaires."""

    df = build_features(make_test_data())

    assert df.iloc[0]["hour"] == 10
    assert df.iloc[0]["day_of_week"] == 5


def test_no_future_leakage():
    """Changer une valeur future ne doit pas modifier le passe."""

    original = make_test_data()

    modified = original.copy()
    modified.loc[10, "rb_utilization"] = 99

    features_original = build_features(original)
    features_modified = build_features(modified)

    # Les features des observations avant l'index 10
    # doivent rester identiques.
    feature_columns = [
        "rb_lag_1",
        "rb_rolling_mean_4",
        "rb_rolling_mean_12"
    ]

    pd.testing.assert_frame_equal(
        features_original.loc[:9, feature_columns],
        features_modified.loc[:9, feature_columns]
    )
