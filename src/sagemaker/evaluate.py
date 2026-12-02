
import argparse
import json
import tarfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--technology",
        choices=["lte", "nr"],
        required=True,
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--evaluation-file", required=True)
    parser.add_argument(
        "--output-dir",
        default="reports/sagemaker",
    )

    args = parser.parse_args()

    model_dir = Path(args.model_dir)

    # Extraire l'artefact si nécessaire
    archive = model_dir / "model.tar.gz"
    if archive.exists():
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            for member in members:
                destination = (model_dir / member.name).resolve()
                if not destination.is_relative_to(model_dir.resolve()):
                    raise ValueError("Unsafe archive path")
                if not member.isfile():
                    raise ValueError("Unexpected archive entry")
            tar.extractall(model_dir, members=members)

    model_path = model_dir / f"{args.technology}_xgboost.joblib"
    metadata_path = model_dir / "metadata.json"

    model = joblib.load(model_path)

    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    features = metadata["features"]
    target = metadata["target"]

    df = pd.read_csv(args.evaluation_file)

    X = df[features]
    y = df[target]

    predictions = model.predict(X)

    metrics = {
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
        "r2": float(r2_score(y, predictions)),
    }

    report = {
        "technology": args.technology.upper(),
        "dataset": "chronological_validation",
        "n_samples": len(df),
        "metrics": metrics,
        "model_status": "evaluated_not_promoted",
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{args.technology}_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Report saved: {output_path}")


if __name__ == "__main__":
    main()
