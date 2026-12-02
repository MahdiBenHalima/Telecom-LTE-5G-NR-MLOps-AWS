"""Champion/Challenger decision controller. Safe by default: read-only AWS and local reports.

A promotion is deliberately NOT executed here: a trusted, independently produced
promotion-evaluation artifact and deployment rollback contract are prerequisites.
"""
import argparse
import os
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import boto3

BUCKET = os.environ["MODEL_BUCKET"]
REGION = "us-east-1"
COMPARISON_DIR = Path("data/challenger_comparisons")
DECISION_DIR = Path("data/promotion_decisions")
VERSION_RE = re.compile(r"v[1-9][0-9]*\Z")
SHA_RE = re.compile(r"[a-f0-9]{64}\Z")
MAE_MAX_DEGRADATION = 0.02
RMSE_MAX_DEGRADATION = 0.05
PREDICTION_TOLERANCE = 1e-6


def number(value, label, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid numeric value: {label}")
    value = float(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} below minimum")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} above maximum")
    return value


def s3_json(s3, key):
    response = s3.get_object(Bucket=BUCKET, Key=key)
    body = response["Body"]
    try:
        return json.loads(body.read())
    finally:
        body.close()


def validate_version(value, label):
    if not isinstance(value, str) or VERSION_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def registered_metadata(s3, tech, version):
    key = f"model-registry/{tech}/versions/{version}/metadata.json"
    data = s3_json(s3, key)
    if data.get("version") != version or data.get("technology") != tech.upper():
        raise ValueError(f"Registry metadata mismatch: {tech}/{version}")
    if not isinstance(data.get("sha256"), str) or not SHA_RE.fullmatch(data["sha256"]):
        raise ValueError(f"Missing registry archive SHA256: {tech}/{version}")
    return data


def champion_version(s3, tech):
    pointer = s3_json(s3, f"model-registry/{tech}/champion.json")
    # Fail closed if the deployed pointer uses a different schema.
    version = pointer.get("version")
    return validate_version(version, f"{tech} champion pointer version")


def find_comparison(tech, champion, challenger, path_override=None):
    path = Path(path_override) if path_override else (
        COMPARISON_DIR / f"{tech}_{champion}_vs_{challenger}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Comparison report missing: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f), path


def evaluate(tech, report, champion_meta, challenger_meta, actual_champion):
    champion = report["champion_metrics"]
    challenger = report["challenger_metrics"]
    prediction = report["prediction_comparison"]
    cv = validate_version(report.get("champion_version"), "comparison champion version")
    nv = validate_version(report.get("challenger_version"), "comparison challenger version")
    csha = report.get("champion_sha256")
    nsha = report.get("challenger_sha256")
    changed = prediction.get("changed_predictions")
    if isinstance(changed, bool) or not isinstance(changed, int) or changed < 0:
        raise ValueError("Invalid changed_predictions")
    difference = number(prediction.get("max_absolute_difference"), "max_absolute_difference", 0)
    cm = {"mae": number(champion.get("mae"), "champion.mae", 0),
          "rmse": number(champion.get("rmse"), "champion.rmse", 0),
          "high_load_mae": number(champion.get("high_load_mae"), "champion.high_load_mae", 0),
          "congestion_recall": number(champion.get("congestion_recall"), "champion.congestion_recall", 0, 1)}
    nm = {"mae": number(challenger.get("mae"), "challenger.mae", 0),
          "rmse": number(challenger.get("rmse"), "challenger.rmse", 0),
          "high_load_mae": number(challenger.get("high_load_mae"), "challenger.high_load_mae", 0),
          "congestion_recall": number(challenger.get("congestion_recall"), "challenger.congestion_recall", 0, 1)}
    rules = {
        "active_champion_matches": cv == actual_champion,
        "versions_differ": cv != nv,
        "registry_hashes_match_report": csha == champion_meta["sha256"] and nsha == challenger_meta["sha256"],
        "model_archives_differ": champion_meta["sha256"] != challenger_meta["sha256"],
        "serialized_models_differ": bool(champion_meta.get("model_content_sha256")) and bool(challenger_meta.get("model_content_sha256")) and champion_meta.get("model_content_sha256") != challenger_meta.get("model_content_sha256"),
        "challenger_provenance_present": challenger_meta.get("dataset_provenance", {}).get("verification_status") == "verified",
        "evaluation_type_declared": report.get("evaluation_type") == "promotion_validation",
        "predictions_changed": changed > 0 and difference > PREDICTION_TOLERANCE,
        "mae_acceptable": nm["mae"] <= cm["mae"] * (1 + MAE_MAX_DEGRADATION),
        "rmse_acceptable": nm["rmse"] <= cm["rmse"] * (1 + RMSE_MAX_DEGRADATION),
        "high_load_mae_not_worse": nm["high_load_mae"] <= cm["high_load_mae"],
        "congestion_recall_not_worse": nm["congestion_recall"] >= cm["congestion_recall"],
        "measurable_improvement": nm["mae"] < cm["mae"] or nm["high_load_mae"] < cm["high_load_mae"] or nm["congestion_recall"] > cm["congestion_recall"],
    }
    eligible = all(rules.values())
    return {
        "technology": tech.upper(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "champion_version": cv,
        "challenger_version": nv,
        "evaluation_type": report.get("evaluation_type"),
        "decision": "ELIGIBLE_FOR_INDEPENDENT_EVIDENCE_REVIEW" if eligible else "REJECTED",
        "approved_for_promotion": False,
        "promotion_executed": False,
        "independent_evaluation_verified": False,
        "rules": rules,
        "failed_rules": [name for name, passed in rules.items() if not passed],
        "champion_metrics": cm,
        "challenger_metrics": nm,
        "champion_sha256": csha,
        "challenger_sha256": nsha,
        "note": "Comparison JSON is untrusted evidence. No S3 promotion until independent evaluation and rollback/deployment contracts are implemented.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technology", choices=("lte", "nr", "all"), default="all")
    parser.add_argument("--challenger-version", help="Required challenger version, e.g. v3")
    parser.add_argument("--comparison", help="Explicit comparison JSON path; only with a single technology")
    args = parser.parse_args()
    if args.comparison and args.technology == "all":
        parser.error("--comparison requires --technology lte or nr")
    if args.challenger_version:
        validate_version(args.challenger_version, "challenger version")
    s3 = boto3.client("s3", region_name=REGION)
    technologies = ("lte", "nr") if args.technology == "all" else (args.technology,)
    for tech in technologies:
        actual_champion = champion_version(s3, tech)
        if args.comparison:
            with open(args.comparison, encoding="utf-8") as f:
                report = json.load(f)
            path = Path(args.comparison)
            challenger_version = validate_version(report.get("challenger_version"), "challenger version")
        else:
            if not args.challenger_version:
                raise ValueError("Specify --challenger-version or --comparison; no version is guessed")
            challenger_version = args.challenger_version
            report, path = find_comparison(tech, actual_champion, challenger_version)
        if args.challenger_version and challenger_version != args.challenger_version:
            raise ValueError("Challenger version mismatch")
        champion_meta = registered_metadata(s3, tech, actual_champion)
        challenger_meta = registered_metadata(s3, tech, challenger_version)
        result = evaluate(tech, report, champion_meta, challenger_meta, actual_champion)
        result["comparison_path"] = str(path)
        DECISION_DIR.mkdir(parents=True, exist_ok=True)
        output = DECISION_DIR / f"{tech}_{actual_champion}_vs_{challenger_version}_decision.json"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n{tech.upper()}: {result['decision']}")
        print(f"Failed rules: {result['failed_rules']}")
        print(f"Promotion executed: {result['promotion_executed']}")
        print(f"Decision report: {output}")
    print("\nPROMOTION_CONTROL_COMPLETED_NO_AWS_WRITES")


if __name__ == "__main__":
    main()
