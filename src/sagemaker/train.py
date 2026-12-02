
import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor


# ============================================================
# 1. FEATURES LTE / NR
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


# ============================================================
# 2. CHAMPION / CHALLENGER CONFIGURATIONS
# ============================================================

MODEL_CONFIGS = {
    "champion": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
    "challenger": {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
    },
}


# ============================================================
# 3. TRAINING
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="LTE/NR XGBoost Champion-Challenger Training"
    )

    parser.add_argument(
        "--technology",
        choices=["lte", "nr"],
        required=True,
    )

    parser.add_argument(
        "--train-dir",
        default=os.environ.get(
            "SM_CHANNEL_TRAIN",
            "data/sagemaker/lte",
        ),
    )

    parser.add_argument(
        "--model-dir",
        default=os.environ.get(
            "SM_MODEL_DIR",
            "models/sagemaker",
        ),
    )

    parser.add_argument(
        "--model-variant",
        choices=["champion", "challenger"],
        default=os.environ.get(
            "MODEL_VARIANT",
            "champion",
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Load training dataset
    # --------------------------------------------------------

    train_path = Path(args.train_dir) / "train.csv"

    if not train_path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    print(f"Loading: {train_path}")

    df = pd.read_csv(train_path)

    features = FEATURES[args.technology]

    required_columns = features + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing training columns: {missing_columns}"
        )

    X = df[features]
    y = df[TARGET]

    if X.empty:
        raise ValueError("Training dataset is empty")

    # --------------------------------------------------------
    # Select model configuration
    # --------------------------------------------------------

    model_params = MODEL_CONFIGS[
        args.model_variant
    ].copy()

    model = XGBRegressor(
        **model_params,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("=" * 60)
    print(f"Technology: {args.technology.upper()}")
    print(f"Model variant: {args.model_variant}")
    print(f"Rows: {len(X)}")
    print(f"Features: {len(features)}")
    print(f"Hyperparameters: {model_params}")
    print("=" * 60)

    model.fit(X, y)

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    output_dir = Path(args.model_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        output_dir
        / f"{args.technology}_xgboost.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {
        "technology": args.technology.upper(),
        "target": TARGET,
        "features": features,
        "prediction_horizon_minutes": 15,
        "algorithm": "XGBoost",
        "model_variant": args.model_variant,
        "hyperparameters": {
            **model_params,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": 42,
        },
        "training_rows": len(X),
        "status": "trained_not_evaluated",
    }

    metadata_path = output_dir / "metadata.json"

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print("=" * 60)
    print("Training completed.")
    print(f"Model: {model_path}")
    print(f"Metadata: {metadata_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
