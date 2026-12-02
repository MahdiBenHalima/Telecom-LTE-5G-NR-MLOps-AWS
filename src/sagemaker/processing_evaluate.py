
import json
import tarfile
from pathlib import Path
import subprocess
import sys

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "--quiet",
    "numpy==1.24.4",
    "pandas==1.5.3",
    "xgboost==2.1.4",
    "joblib==1.5.1",
])

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


MODEL_DIR = Path("/opt/ml/processing/model")
EVALUATION_DIR = Path("/opt/ml/processing/evaluation")
OUTPUT_DIR = Path("/opt/ml/processing/output")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    archive_path = MODEL_DIR / "model.tar.gz"

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(MODEL_DIR, filter="data")

    metadata_path = MODEL_DIR / "metadata.json"

    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    technology = metadata["technology"].lower()
    features = metadata["features"]
    target = metadata["target"]

    model_path = MODEL_DIR / f"{technology}_xgboost.joblib"
    model = joblib.load(model_path)

    evaluation_path = EVALUATION_DIR / "evaluation.csv"
    df = pd.read_csv(evaluation_path)

    X = df[features]
    y = df[target]

    predictions = model.predict(X)

    report = {
        "technology": technology.upper(),
        "dataset": "chronological_validation",
        "n_samples": len(df),
        "metrics": {
            "mae": float(mean_absolute_error(y, predictions)),
            "rmse": float(
                np.sqrt(mean_squared_error(y, predictions))
            ),
            "r2": float(r2_score(y, predictions)),
        },
        "model_status": "evaluated_not_promoted",
    }

    output_path = OUTPUT_DIR / "evaluation.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Evaluation report saved: {output_path}")


if __name__ == "__main__":
    main()
