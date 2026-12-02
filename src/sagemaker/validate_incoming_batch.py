import argparse
import os
import csv
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pandas as pd
from boto3.s3.transfer import TransferConfig
from botocore.config import Config


BUCKET = os.getenv("MODEL_BUCKET", "radio-mlops-example-not-configured")
PREFIX = "datasets/incoming"
REGION = "us-east-1"

MIN_ROWS = 100
MAX_AGE_DAYS = 7
FUTURE_TOLERANCE_MINUTES = 15

EXPECTED_COLUMNS = [
    "base_station",
    "sector",
    "timestamp",
    "rb_utilization",
    "rrc_users",
    "max_rrc_users",
    "active_users_dl",
    "active_users_ul",
    "max_active_users_dl",
    "max_active_users_ul",
    "data_volume_dl",
    "data_volume_ul",
    "cqi_rank_1",
    "cqi_rank_2",
    "cqi_rank_3",
    "cqi_rank_4",
    "mimo_rank_dl",
]

NULLABLE_FEATURES = {
    "active_users_dl",
    "active_users_ul",
    "cqi_rank_1",
    "cqi_rank_2",
    "cqi_rank_3",
    "cqi_rank_4",
    "mimo_rank_dl",
}


def log(message):
    """Progression sur stderr ; rapport JSON sur stdout."""
    print(message, file=sys.stderr, flush=True)


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def create_s3_client():
    return boto3.client(
        "s3",
        region_name=REGION,
        config=Config(
            connect_timeout=15,
            read_timeout=60,
            retries={
                "mode": "standard",
                "total_max_attempts": 3,
            },
        ),
    )


def download_object(s3, key, destination, expected_hash):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        log(f"Verification du fichier local : {destination.name}")

        if calculate_sha256(destination) == expected_hash:
            log("SHA-256 conforme : fichier local reutilise.")
            return

        log("SHA-256 different : nouveau telechargement.")

    log(f"Telechargement : s3://{BUCKET}/{key}")

    transferred = 0
    last_display = time.monotonic()

    def progress(bytes_amount):
        nonlocal transferred, last_display

        transferred += bytes_amount
        now = time.monotonic()

        if now - last_display >= 2:
            log(
                f"  {destination.name} : "
                f"{transferred / (1024 ** 2):.1f} Mio recus"
            )
            last_display = now

    s3.download_file(
        BUCKET,
        key,
        str(destination),
        Callback=progress,
        Config=TransferConfig(
            use_threads=False,
            num_download_attempts=2,
        ),
    )

    log(
        "Telechargement termine : "
        f"{destination.stat().st_size / (1024 ** 2):.1f} Mio"
    )


def validate_freshness(df, now, max_age_days):
    errors = []

    timestamps = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce",
    )

    invalid_count = int(timestamps.isna().sum())
    earliest = timestamps.min()
    latest = timestamps.max()

    if invalid_count:
        errors.append("INVALID_TIMESTAMPS")

    future_count = int(
        (
            timestamps
            > now + pd.Timedelta(minutes=FUTURE_TOLERANCE_MINUTES)
        ).sum()
    )

    if future_count:
        errors.append("FUTURE_TIMESTAMPS")

    if pd.isna(latest):
        age_days = None
        errors.append("NO_VALID_TIMESTAMP")
    else:
        age_days = (now - latest).total_seconds() / 86400

        if age_days > max_age_days:
            errors.append("STALE_DATA")

    observations = df[["base_station", "sector"]].copy()
    observations["timestamp"] = timestamps

    duplicates = int(
        observations.duplicated(
            subset=["base_station", "sector", "timestamp"]
        ).sum()
    )

    if duplicates:
        errors.append("DUPLICATE_OBSERVATIONS")

    return {
        "fresh": not errors,
        "earliest_timestamp": (
            earliest.isoformat() if pd.notna(earliest) else None
        ),
        "latest_timestamp": (
            latest.isoformat() if pd.notna(latest) else None
        ),
        "age_days": (
            round(age_days, 2) if age_days is not None else None
        ),
        "max_age_days": max_age_days,
        "invalid_timestamps": invalid_count,
        "future_timestamps": future_count,
        "duplicates": duplicates,
        "errors": errors,
    }


def validate_dataset(
    s3,
    tech,
    item,
    batch_id,
    workdir,
    now,
    max_age_days,
):
    result = {
        "valid": False,
        "integrity_valid": False,
        "training_eligible": False,
        "rows": None,
        "columns": [],
        "sha256": None,
        "freshness": None,
        "numeric_quality": {},
        "warnings": [],
        "errors": [],
    }

    errors = result["errors"]

    if not isinstance(item, dict):
        errors.append("INVALID_DATASET_MANIFEST")
        return result

    expected_key = f"{PREFIX}/{batch_id}/{tech}_radio_clean.csv"

    if item.get("key") != expected_key:
        errors.append("INVALID_S3_KEY")
        return result

    expected_hash = item.get("sha256")

    if not isinstance(expected_hash, str) or not re.fullmatch(
        r"[a-fA-F0-9]{64}", expected_hash
    ):
        errors.append("INVALID_SHA256")
        return result

    expected_hash = expected_hash.lower()
    path = workdir / f"{tech}_radio_clean.csv"

    try:
        download_object(
            s3=s3,
            key=expected_key,
            destination=path,
            expected_hash=expected_hash,
        )

        log(f"{tech.upper()} : controle SHA-256")

        actual_hash = calculate_sha256(path)
        result["sha256"] = actual_hash

        if actual_hash != expected_hash:
            errors.append("SHA256_MISMATCH")
            return result

        result["integrity_valid"] = True

        # Vérifier l'en-tête brut avant le renommage éventuel par pandas.
        with open(
            path,
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            header = next(csv.reader(file), [])

        result["columns"] = header

        if len(header) != len(set(header)):
            errors.append("DUPLICATE_COLUMN_NAMES")
            return result

        missing_columns = sorted(set(EXPECTED_COLUMNS) - set(header))
        unexpected_columns = sorted(set(header) - set(EXPECTED_COLUMNS))

        if missing_columns:
            errors.append("MISSING_COLUMNS")
            result["missing_columns"] = missing_columns

        if unexpected_columns:
            errors.append("UNEXPECTED_COLUMNS")
            result["unexpected_columns"] = unexpected_columns

        if missing_columns or unexpected_columns:
            return result

        log(f"{tech.upper()} : lecture et validation CSV")

        df = pd.read_csv(
            path,
            encoding="utf-8-sig",
            dtype={
                "base_station": "string",
                "sector": "string",
            },
            skip_blank_lines=False,
        )

        result["rows"] = len(df)

        if len(df) < MIN_ROWS:
            errors.append("INSUFFICIENT_ROWS")

        if df.empty:
            errors.append("EMPTY_DATASET")

        if df.isna().all(axis=1).any():
            errors.append("COMPLETELY_EMPTY_ROWS")

        for column in ("base_station", "sector"):
            invalid = (
                df[column].isna()
                | df[column].str.strip().eq("").fillna(False)
            )

            if invalid.any():
                errors.append(f"INVALID_IDENTIFIER:{column}")

        for column in EXPECTED_COLUMNS[3:]:
            raw = df[column]
            values = pd.to_numeric(raw, errors="coerce")

            missing = raw.isna()
            non_numeric = raw.notna() & values.isna()
            infinite = values.isin([float("inf"), float("-inf")])

            missing_count = int(missing.sum())
            missing_ratio = (
                missing_count / len(df) if len(df) else 0.0
            )

            result["numeric_quality"][column] = {
                "missing_count": missing_count,
                "missing_percent": round(missing_ratio * 100, 4),
                "non_numeric_count": int(non_numeric.sum()),
                "infinite_count": int(infinite.sum()),
            }

            if non_numeric.any():
                errors.append(f"NON_NUMERIC_VALUES:{column}")

            if infinite.any():
                errors.append(f"INFINITE_VALUES:{column}")

            if missing_count:
                if column not in NULLABLE_FEATURES:
                    errors.append(f"MISSING_REQUIRED_VALUES:{column}")
                elif missing_count == len(df):
                    errors.append(f"ENTIRELY_MISSING_FEATURE:{column}")
                else:
                    result["warnings"].append(
                        f"MISSING_FEATURE_VALUES:{column}"
                    )

            if (values < 0).any():
                errors.append(f"NEGATIVE_VALUES:{column}")

            if column == "rb_utilization":
                if (values > 100).any():
                    errors.append("RB_UTILIZATION_OUT_OF_RANGE")

                finite_values = values[values.notna() & ~infinite]

                result["rb_utilization_min"] = (
                    float(finite_values.min())
                    if not finite_values.empty
                    else None
                )
                result["rb_utilization_max"] = (
                    float(finite_values.max())
                    if not finite_values.empty
                    else None
                )

        freshness = validate_freshness(
            df=df,
            now=now,
            max_age_days=max_age_days,
        )

        result["freshness"] = freshness

        # L'ancienneté seule ne rend pas le contenu invalide.
        # Elle bloque cependant l'admissibilité technique.
        for error in freshness["errors"]:
            if error != "STALE_DATA":
                errors.append(error)

        result["valid"] = result["integrity_valid"] and not errors
        result["training_eligible"] = (
            result["valid"] and freshness["fresh"]
        )

        log(
            f"{tech.upper()} : "
            f"valid={result['valid']}, "
            f"training_eligible={result['training_eligible']}, "
            f"warnings={len(result['warnings'])}"
        )

    except Exception as exc:
        result["valid"] = False
        result["training_eligible"] = False
        errors.append("DATASET_VALIDATION_ERROR")
        result["error_detail"] = f"{type(exc).__name__}: {exc}"

    return result


def evaluate_training_policy(manifest, technical_eligible):
    """
    Distingue une simulation déclarée d'une autorisation de production.

    Aucun entraînement automatique n'est autorisé par cette version.
    Les marqueurs du manifeste ne prouvent pas la provenance.
    """
    simulation = manifest.get("simulation")
    origin = manifest.get("data_origin")
    production_allowed = manifest.get("production_training_allowed")

    simulation_declared = (
        simulation is True
        and origin == "simulation"
        and production_allowed is False
    )

    reasons = []

    if not technical_eligible:
        reasons.append("TECHNICAL_VALIDATION_FAILED")

    if simulation_declared:
        reasons.append("SIMULATION_NOT_ALLOWED_FOR_PRODUCTION")
    else:
        reasons.append("PRODUCTION_PROVENANCE_NOT_VERIFIED")

    reasons.extend([
        "HISTORICAL_OVERLAP_NOT_VERIFIED",
        "AUTOMATIC_EXECUTION_NOT_ENABLED",
    ])

    return {
        "data_origin": origin or "unknown",
        "simulation_declared": simulation_declared,
        "simulation_validation_passed": (
            simulation_declared and technical_eligible
        ),
        "production_training_authorized": False,
        "automatic_training_authorized": False,
        "blocking_reasons": reasons,
    }


def validate_batch(
    batch_id,
    workdir,
    max_age_days=MAX_AGE_DAYS,
):
    if not re.fullmatch(r"batch-[A-Za-z0-9_-]{8,60}", batch_id):
        raise ValueError("Invalid batch ID")

    if not math.isfinite(max_age_days) or max_age_days <= 0:
        raise ValueError("max_age_days must be finite and positive")

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    s3 = create_s3_client()
    now = pd.Timestamp.now(tz="UTC")

    manifest_key = f"{PREFIX}/{batch_id}/manifest.json"
    log(f"Lecture du manifeste : s3://{BUCKET}/{manifest_key}")

    response = s3.get_object(
        Bucket=BUCKET,
        Key=manifest_key,
    )

    body = response["Body"]

    try:
        manifest = json.loads(body.read())
    finally:
        body.close()

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")

    if manifest.get("batch_id") != batch_id:
        raise ValueError("Manifest batch mismatch")

    results = {}

    for tech in ("lte", "nr"):
        results[tech] = validate_dataset(
            s3=s3,
            tech=tech,
            item=manifest.get(tech),
            batch_id=batch_id,
            workdir=workdir,
            now=now,
            max_age_days=max_age_days,
        )

    integrity_valid = all(
        result["integrity_valid"] for result in results.values()
    )
    valid = all(
        result["valid"] for result in results.values()
    )

    # Ce champ concerne uniquement les contrôles techniques.
    training_eligible = all(
        result["training_eligible"] for result in results.values()
    )

    training_policy = evaluate_training_policy(
        manifest=manifest,
        technical_eligible=training_eligible,
    )

    return {
        "batch_id": batch_id,
        "validated_at": now.isoformat(),
        "integrity_valid": integrity_valid,
        "valid": valid,
        "training_eligible": training_eligible,
        "validation_scope": "integrity_schema_quality_freshness",
        "provenance_verified": False,
        "historical_overlap_checked": False,
        # Ce script ne lance pas le prétraitement pour ce batch.
        "training_preprocessing_verified": False,
        "automatic_training_authorized": (
            training_policy["automatic_training_authorized"]
        ),
        "training_policy": training_policy,
        "datasets": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validation des batches LTE/NR depuis S3."
    )

    parser.add_argument("--batch-id", required=True)
    parser.add_argument(
        "--workdir",
        default="data/incoming_validation",
    )
    parser.add_argument(
        "--max-age-days",
        type=float,
        default=MAX_AGE_DAYS,
    )

    args = parser.parse_args()

    try:
        result = validate_batch(
            batch_id=args.batch_id,
            workdir=args.workdir,
            max_age_days=args.max_age_days,
        )

    except KeyboardInterrupt:
        log("Validation interrompue pendant son execution.")
        raise SystemExit(130)

    except Exception as exc:
        result = {
            "batch_id": args.batch_id,
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "integrity_valid": False,
            "valid": False,
            "training_eligible": False,
            "automatic_training_authorized": False,
            "training_policy": {
                "data_origin": "unknown",
                "simulation_declared": False,
                "simulation_validation_passed": False,
                "production_training_authorized": False,
                "automatic_training_authorized": False,
                "blocking_reasons": ["BATCH_VALIDATION_ERROR"],
            },
            "errors": ["BATCH_VALIDATION_ERROR"],
            "error_detail": f"{type(exc).__name__}: {exc}",
        }

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    # 0 = contrôles techniques réussis.
    # 1 = contrôles techniques refusés ou erreur.
    # Ce code de sortie n'autorise jamais à lui seul SageMaker.
    if not result["valid"] or not result["training_eligible"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()