"""Compare the simulation models on the separate Zenodo Dataset_01 collection."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import boto3
import numpy as np
import pandas as pd

from src.feature_engineering import KEYS, build_features, build_target
from src.sagemaker.compare_registered_versions import (
    BUCKET, REGION, champion_version, load_registered_model, metrics_for,
)
from src.sagemaker.prepare_data import FEATURES, TARGET

ARCHIVE_MD5 = "cba4e8c2887c0d9382c6a63736fe5ad5"
SOURCE = "https://doi.org/10.5281/zenodo.17815388"
# The Dataset_02 source window covers both the v1 training and the replay.
DATASET_02_START = pd.Timestamp("2025-02-07T19:45:00Z")
MEMBERS = {
    "lte": ("Dataset_01_LTE_2100.csv", "4G"),
    "nr": ("Dataset_01_NR_1800.csv", "5G"),
}


def evaluate(archive, s3, tech, model_loader=None):
    name, prefix = MEMBERS[tech]
    columns = {
        "Base station": "base_station", "Sector": "sector", "Timestamp": "timestamp",
        f"{prefix} RB utilization": "rb_utilization", f"{prefix} RRC users": "rrc_users",
    }
    with archive.open(f"Dataset_01/Baseband_02/{name}") as raw:
        frame = pd.read_csv(raw, usecols=list(columns)).rename(columns=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    start, end = frame["timestamp"].min(), frame["timestamp"].max()
    if pd.isna(end) or end >= DATASET_02_START:
        raise ValueError(f"{tech}: collection overlaps the training source window")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{tech}: missing or duplicated cell/timestamp key")
    frame = frame.loc[frame["rb_utilization"].between(0, 100)].copy()
    if tech == "lte":
        frame = frame.loc[np.isfinite(frame["rrc_users"]) & frame["rrc_users"].ge(0)]
    prepared = build_target(build_features(frame))
    history_start = prepared.groupby(KEYS[:2])["timestamp"].transform("min")
    warmup = pd.Timedelta(minutes=15 * (672 if tech == "nr" else 96))
    ready = prepared.loc[
        (prepared["timestamp"] >= history_start + warmup) & prepared[TARGET].notna()
    ]
    features = FEATURES[tech]
    complete = ready.loc[np.isfinite(ready[features]).all(axis=1)]
    if len(complete) < 100:
        raise ValueError(f"{tech}: fewer than 100 comparable samples")
    if model_loader is None:
        def model_loader(role):
            active = champion_version(s3, tech)
            if active != "v1":
                raise ValueError(f"{tech}: expected v1 champion in the simulation registry")
            version, expected_run = (
                ("v1", os.environ["CHAMPION_EXECUTION_ID"]) if role == "champion" else ("v2", os.environ["CHALLENGER_EXECUTION_ID"])
            )
            model, digest, _, metadata = load_registered_model(s3, tech, version)
            if metadata.get("pipeline_execution_id") != expected_run:
                raise ValueError(f"{tech}: unexpected model lineage for {version}")
            return model, digest, version, expected_run

    models = {}
    for role in ("champion", "challenger"):
        model, digest, version, expected_run = model_loader(role)
        if model.get_booster().feature_names != features:
            raise ValueError(f"{tech}/{version}: model feature order mismatch")
        predictions = np.asarray(model.predict(complete[features]), dtype=float)
        if predictions.shape != (len(complete),) or not np.isfinite(predictions).all():
            raise ValueError(f"{tech}/{version}: invalid predictions")
        models[role] = {
            "version": version, "sha256": digest, "execution": expected_run,
            "metrics": metrics_for(complete[TARGET].to_numpy(), predictions),
        }
    old, new = (models[role]["metrics"] for role in ("champion", "challenger"))
    gain = (old["mae"] - new["mae"]) / old["mae"] if old["mae"] else 0.0
    coverage = len(complete) / len(ready)
    return {
        "member": name, "start": start.isoformat(), "end": end.isoformat(),
        "rows_with_target_after_warmup": len(ready), "same_rows_scored": len(complete),
        "retained_fraction": coverage, "relative_mae_gain": gain,
        "quality_gate_passed": coverage >= 0.95,
        "metric_gate_passed": gain >= 0.01 and new["rmse"] <= old["rmse"],
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as raw:
        if hashlib.file_digest(raw, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("Archive does not match the published Dataset_01 checksum")
    s3 = boto3.client("s3", region_name=REGION)
    with ZipFile(args.archive) as archive:
        results = {tech: evaluate(archive, s3, tech) for tech in MEMBERS}
    report = {
        "source": SOURCE, "archive_md5": ARCHIVE_MD5, "simulation_registry": BUCKET,
        "evaluation_scope": "independent_external_collection",
        "timezone_convention": "Naive source timestamps read as UTC, consistent with the project pipeline",
        "minimum_complete_case_fraction": 0.95, "minimum_relative_mae_gain": 0.01,
        "promotion_authorized": False, "decision": "KEEP_CHAMPIONS", "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
