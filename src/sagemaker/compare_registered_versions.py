"""Read-only Champion/Challenger comparison on a historical holdout.

A historical holdout is diagnostic, NOT independent promotion authorization.
Only load trusted model artifacts (joblib/pickle executes code).
"""
import argparse
import hashlib
import io
import json
import os
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.sagemaker.prepare_data import FEATURES, TARGET

BUCKET = os.getenv("MODEL_BUCKET", "")
REGION = os.getenv("AWS_REGION", "us-east-1")
HIGH_LOAD_THRESHOLD = 60.0
TOLERANCE = 1e-6
VERSION_RE = re.compile(r"v[1-9][0-9]*\Z")
HASH_RE = re.compile(r"[0-9a-f]{64}\Z")


def read_object(s3, key):
    response = s3.get_object(Bucket=BUCKET, Key=key)
    body = response["Body"]
    try:
        return body.read()
    finally:
        body.close()


def read_json(s3, key):
    return json.loads(read_object(s3, key))


def valid_version(version):
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid model version: {version!r}")
    return version


def champion_version(s3, technology):
    pointer = read_json(s3, f"model-registry/{technology}/champion.json")
    return valid_version(pointer.get("version"))


def load_registered_model(s3, technology, version):
    valid_version(version)
    prefix = f"model-registry/{technology}/versions/{version}"
    metadata = read_json(s3, f"{prefix}/metadata.json")
    if metadata.get("version") != version or metadata.get("technology") != technology.upper():
        raise ValueError(f"Registry metadata mismatch: {technology}/{version}")
    archive_bytes = read_object(s3, f"{prefix}/model.tar.gz")
    archive_hash = hashlib.sha256(archive_bytes).hexdigest()
    if metadata.get("sha256") != archive_hash:
        raise ValueError(f"Archive SHA256 mismatch: {technology}/{version}")
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith((".joblib", ".pkl"))]
        if len(members) != 1:
            raise ValueError(f"Expected one serialized model in {technology}/{version}")
        model_file = tar.extractfile(members[0])
        if model_file is None:
            raise ValueError("Model member unreadable")
        model_bytes = model_file.read()
    content_hash = hashlib.sha256(model_bytes).hexdigest()
    stored_hash = metadata.get("model_content_sha256")
    if stored_hash is not None and stored_hash != content_hash:
        raise ValueError(f"Serialized model SHA256 mismatch: {technology}/{version}")
    # Deserialize only trusted artifacts from the controlled model registry.
    model = joblib.load(io.BytesIO(model_bytes))
    return model, archive_hash, content_hash, metadata


def metrics_for(y, predictions):
    high_mask = y >= HIGH_LOAD_THRESHOLD
    count = int(high_mask.sum())
    return {
        "n_samples": int(len(y)),
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
        "r2": float(r2_score(y, predictions)) if len(y) > 1 else None,
        "high_load_count": count,
        "high_load_mae": float(mean_absolute_error(y[high_mask], predictions[high_mask])) if count else None,
        "congestion_recall": float(np.mean(predictions[high_mask] >= HIGH_LOAD_THRESHOLD)) if count else None,
    }


def compare(technology, challenger, test_path=None, champion=None):
    s3 = boto3.client("s3", region_name=REGION)
    active_champion = champion_version(s3, technology)
    champion = champion or active_champion
    if champion != active_champion:
        raise ValueError(f"Requested champion {champion} is not active ({active_champion})")
    if champion == challenger:
        raise ValueError("Champion and challenger versions must differ")
    path = Path(test_path or f"data/independent_test/{technology}/test.csv")
    summary_path = path.with_name("test_summary.json")
    if not path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Missing test.csv or test_summary.json in {path.parent}")
    test_bytes = path.read_bytes()
    test_hash = hashlib.sha256(test_bytes).hexdigest()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("dataset") != "independent_historical_test":
        raise ValueError("Unexpected dataset type in test summary")
    df = pd.read_csv(io.BytesIO(test_bytes))
    if df.empty or summary.get("test_rows") != len(df):
        raise ValueError("Test row count mismatch or empty dataset")
    recorded_hashes = [summary.get(k) for k in ("test_sha256", "sha256", "dataset_sha256") if summary.get(k)]
    if any(not isinstance(h, str) or not HASH_RE.fullmatch(h) or h != test_hash for h in recorded_hashes):
        raise ValueError("Historical test SHA256 mismatch")
    features = FEATURES[technology]
    missing = [c for c in features + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing test columns: {missing}")
    X = df[features]
    y = df[TARGET].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Target contains NaN or infinite values")
    x_numeric = X.to_numpy(dtype=float)
    if np.isinf(x_numeric).any():
        raise ValueError("Features contain infinite values")
    missing_feature_count = int(np.isnan(x_numeric).sum())
    if missing_feature_count:
        print(f"{technology.upper()}: {missing_feature_count} missing feature values (NaN); model handles them without imputation")
    predictions = {}
    metrics = {}
    archive_hashes = {}
    content_hashes = {}
    provenance = {}
    for role, version in (("champion", champion), ("challenger", challenger)):
        model, archive_hash, content_hash, metadata = load_registered_model(s3, technology, version)
        pred = np.asarray(model.predict(X), dtype=float)
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid prediction shape/values for {version}")
        predictions[role] = pred
        metrics[role] = metrics_for(y, pred)
        archive_hashes[role] = archive_hash
        content_hashes[role] = content_hash
        provenance[role] = metadata.get("dataset_provenance", {}).get("verification_status") == "verified"
    diff = np.abs(predictions["champion"] - predictions["challenger"])
    changed = int(np.count_nonzero(diff > TOLERANCE))
    result = {
        "technology": technology.upper(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "historical_test_diagnostic_only",
        "dataset": str(path),
        "dataset_sha256": test_hash,
        "dataset_hash_verified_against_summary": bool(recorded_hashes),
        "independent_promotion_evidence_verified": False,
        "champion_version": champion,
        "challenger_version": challenger,
        "champion_sha256": archive_hashes["champion"],
        "challenger_sha256": archive_hashes["challenger"],
        "champion_model_content_sha256": content_hashes["champion"],
        "challenger_model_content_sha256": content_hashes["challenger"],
        "serialized_models_differ": content_hashes["champion"] != content_hashes["challenger"],
        "challenger_provenance_present": provenance["challenger"],
        "champion_metrics": metrics["champion"],
        "challenger_metrics": metrics["challenger"],
        "prediction_comparison": {
            "tolerance": TOLERANCE,
            "identical_within_tolerance": changed == 0,
            "changed_predictions": changed,
            "max_absolute_difference": float(diff.max()),
            "mean_absolute_difference": float(diff.mean()),
        },
        "promotion_eligible": False,
        "promotion_status": "BLOCKED_DIAGNOSTIC_ONLY",
    }
    output_dir = Path("data/challenger_comparisons")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{technology}_{champion}_vs_{challenger}.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{technology.upper()}: {champion} vs {challenger}")
    print(f"Champion MAE: {metrics['champion']['mae']:.6f}")
    print(f"Challenger MAE: {metrics['challenger']['mae']:.6f}")
    print(f"Serialized models differ: {result['serialized_models_differ']}")
    print(f"Changed predictions: {changed}")
    print(f"Promotion: {result['promotion_status']}")
    print(f"Report: {output_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technology", choices=("lte", "nr", "all"), default="all")
    parser.add_argument("--challenger-version", required=True)
    parser.add_argument("--champion-version", help="Optional check against active Champion")
    args = parser.parse_args()
    valid_version(args.challenger_version)
    if args.champion_version:
        valid_version(args.champion_version)
    for tech in (("lte", "nr") if args.technology == "all" else (args.technology,)):
        compare(tech, args.challenger_version, champion=args.champion_version)
    print("COMPARISON_COMPLETED_NO_AWS_WRITES")


if __name__ == "__main__":
    main()
