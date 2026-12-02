
import numpy as np
import pandas as pd

KEYS = ["base_station", "sector", "timestamp"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], utc=True
    )

    data = data.sort_values(KEYS).reset_index(drop=True)

    if data.duplicated(KEYS).any():
        raise ValueError("Doublons station/secteur/timestamp")

    # Variables temporelles en UTC
    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    # Heure décimale de l'observation actuelle (t)
    hour_decimal = (
            data["timestamp"].dt.hour
            + data["timestamp"].dt.minute / 60
            + data["timestamp"].dt.second / 3600
    )

    # Encodage cyclique de l'heure actuelle
    data["hour_sin"] = np.sin(
        2 * np.pi * hour_decimal / 24
    )

    # Lags à des instants exacts
    for lag in [1, 48, 96, 672]:
        reference = data[
            ["base_station", "sector", "timestamp", "rb_utilization"]
        ].copy()

        reference["timestamp"] += pd.Timedelta(
            minutes=15 * lag
        )

        reference = reference.rename(
            columns={"rb_utilization": f"rb_lag_{lag}"}
        )

        data = data.merge(
            reference,
            on=KEYS,
            how="left",
            validate="one_to_one",
            sort=False
        )

    # Fenêtres complètes incluant la mesure actuelle
    # Calculer une seule fois les lags de 1 à 11

    window_columns = ["rb_utilization"]

    for lag in range(1, 12):
        col = f"_window_lag_{lag}"

        reference = data[
            ["base_station", "sector", "timestamp", "rb_utilization"]
        ].copy()

        reference["timestamp"] += pd.Timedelta(
            minutes=15 * lag
        )

        reference = reference.rename(
            columns={"rb_utilization": col}
        )

        data = data.merge(
            reference,
            on=KEYS,
            how="left",
            validate="one_to_one",
            sort=False
        )

        window_columns.append(col)

    # Moyenne sur 4 observations : t, t-15, t-30, t-45
    data["rb_rolling_mean_4"] = (
        data[window_columns[:4]].mean(
            axis=1,
            skipna=False
        )
    )

    # Moyenne sur 12 observations : t jusqu'à t-165 minutes
    data["rb_rolling_mean_12"] = (
        data[window_columns[:12]].mean(
            axis=1,
            skipna=False
        )
    )

    # Différence entre RB actuel et moyenne récente
    data["rb_vs_mean_4"] = (
            data["rb_utilization"] - data["rb_rolling_mean_4"]
    )

    # Supprimer les colonnes temporaires
    data = data.drop(
        columns=[
            f"_window_lag_{lag}"
            for lag in range(1, 12)
        ]
    )

    return data


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    future = data[
        ["base_station", "sector", "timestamp", "rb_utilization"]
    ].copy()

    # La valeur mesurée à t+15 doit être associée à t.
    future["timestamp"] -= pd.Timedelta(minutes=15)

    future = future.rename(
        columns={"rb_utilization": "target_rb_t15"}
    )

    data = data.merge(
        future,
        on=["base_station", "sector", "timestamp"],
        how="left",
        validate="one_to_one",
    )

    return data
