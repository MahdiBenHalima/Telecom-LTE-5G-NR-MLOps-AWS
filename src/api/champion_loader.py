
import hashlib
import io
import json
import logging
import os
import re
import tarfile
import threading
import time

from pathlib import PurePosixPath

import boto3
import joblib


# ============================================================
# 1. CONFIGURATION
# ============================================================

LOGGER = logging.getLogger(__name__)

BUCKET = os.getenv(
    "MODEL_BUCKET",
    "",
)

REGION = os.getenv(
    "AWS_REGION",
    "us-east-1",
)

CHECK_INTERVAL = max(
    1,
    int(os.getenv("CHAMPION_CHECK_INTERVAL", "60")),
)

VERSION_PATTERN = re.compile(r"^v[0-9]+$")

_s3 = boto3.client(
    "s3",
    region_name=REGION,
)

_lock = threading.RLock()

_cache = {}


# ============================================================
# 2. TECHNOLOGY VALIDATION
# ============================================================

def normalize_technology(technology):
    tech = str(technology).lower()

    if tech not in ("lte", "nr"):
        raise ValueError(
            f"Unsupported technology: {technology}"
        )

    return tech


# ============================================================
# 3. GET CHAMPION POINTER FROM S3
# ============================================================

def get_champion_info(technology):
    tech = normalize_technology(technology)

    response = _s3.get_object(
        Bucket=BUCKET,
        Key=(
            f"model-registry/"
            f"{tech}/champion.json"
        ),
    )

    champion = json.loads(
        response["Body"].read()
    )

    if not isinstance(champion, dict):
        raise ValueError(
            "Invalid champion document"
        )

    if (
        str(
            champion.get("technology", "")
        ).lower()
        != tech
    ):
        raise ValueError(
            "Champion technology mismatch"
        )

    version = champion.get("version")

    if (
        not isinstance(version, str)
        or not VERSION_PATTERN.fullmatch(version)
    ):
        raise ValueError(
            "Invalid Champion version"
        )

    return champion


# ============================================================
# 4. DOWNLOAD MODEL FROM S3
# ============================================================

def download_model(technology, version):
    tech = normalize_technology(technology)

    if (
        not isinstance(version, str)
        or not VERSION_PATTERN.fullmatch(version)
    ):
        raise ValueError(
            "Invalid model version"
        )

    key = (
        f"model-registry/{tech}/versions/"
        f"{version}/model.tar.gz"
    )

    response = _s3.get_object(
        Bucket=BUCKET,
        Key=key,
    )

    archive_bytes = response["Body"].read()

    sha256 = hashlib.sha256(
        archive_bytes
    ).hexdigest()

    with tarfile.open(
        fileobj=io.BytesIO(archive_bytes),
        mode="r:gz",
    ) as archive:

        candidates = [
            member
            for member in archive.getmembers()
            if (
                member.isfile()
                and member.name.endswith(
                    (".joblib", ".pkl")
                )
            )
        ]

        if len(candidates) != 1:
            raise ValueError(
                "Expected exactly one model file"
            )

        member = candidates[0]

        path = PurePosixPath(
            member.name
        )

        if (
            path.is_absolute()
            or ".." in path.parts
        ):
            raise ValueError(
                "Unsafe archive member"
            )

        source = archive.extractfile(
            member
        )

        if source is None:
            raise ValueError(
                "Cannot extract model"
            )

        with source:
            model_bytes = source.read()

    # IMPORTANT:
    # joblib/pickle must only deserialize
    # trusted model artifacts from our
    # controlled S3 model registry.

    model = joblib.load(
        io.BytesIO(model_bytes)
    )

    if not callable(
        getattr(model, "predict", None)
    ):
        raise ValueError(
            "Loaded object is not a prediction model"
        )

    return model, sha256


# ============================================================
# 5. VALIDATE MODEL FEATURES BEFORE ACTIVATION
# ============================================================

def validate_model_features(technology, model):
    """
    Verify that the downloaded model is
    compatible with the features expected
    by the FastAPI inference pipeline.

    The validation runs BEFORE the model
    replaces the currently cached Champion.
    """

    tech = normalize_technology(
        technology
    ).upper()

    # Local import avoids circular import
    # during module initialization.
    from src.inference import get_selected_features

    features = list(
        get_selected_features(tech)
    )

    if not features:
        raise ValueError(
            "Empty feature configuration"
        )

    if hasattr(
        model,
        "feature_names_in_",
    ):
        model_features = list(
            model.feature_names_in_
        )

        if model_features != features:
            raise ValueError(
                "Incompatible feature names/order.\n"
                f"Model: {model_features}\n"
                f"Expected: {features}"
            )

    elif hasattr(
        model,
        "n_features_in_",
    ):
        model_feature_count = int(
            model.n_features_in_
        )

        if model_feature_count != len(features):
            raise ValueError(
                "Incompatible feature count.\n"
                f"Model: {model_feature_count}\n"
                f"Expected: {len(features)}"
            )

    else:
        raise ValueError(
            "Cannot verify model feature compatibility"
        )

    LOGGER.info(
        "Model feature validation passed: %s",
        tech,
    )

    return True


# ============================================================
# 6. LOAD OR REFRESH CHAMPION
# ============================================================

def load_champion_model(
    technology,
    force_check=False,
):
    """
    Load the Champion model from S3.

    Features:
    - in-memory cache per technology
    - periodic S3 Champion pointer check
    - model feature validation
    - atomic cache replacement
    - fallback to last working model
    """

    tech = normalize_technology(
        technology
    )

    now = time.monotonic()

    with _lock:

        cached = _cache.get(tech)

        # ----------------------------------------------------
        # Return cached model if check interval not elapsed
        # ----------------------------------------------------

        if (
            cached is not None
            and not force_check
            and (
                now - cached["last_checked"]
                < CHECK_INTERVAL
            )
        ):
            return cached["bundle"]

        try:

            # ------------------------------------------------
            # Read active Champion version from S3
            # ------------------------------------------------

            champion = get_champion_info(
                tech
            )

            version = champion["version"]

            # ------------------------------------------------
            # Champion version unchanged
            # ------------------------------------------------

            if (
                cached is not None
                and cached["bundle"]["version"]
                == version
            ):
                cached["last_checked"] = now

                return cached["bundle"]

            # ------------------------------------------------
            # Download new Champion candidate
            # ------------------------------------------------

            model, sha256 = download_model(
                tech,
                version,
            )

            # ------------------------------------------------
            # Validate BEFORE replacing cached model
            # ------------------------------------------------

            validate_model_features(
                tech,
                model,
            )

            # ------------------------------------------------
            # Prepare new model bundle
            # ------------------------------------------------

            new_bundle = {
                "technology": tech.upper(),
                "version": version,
                "model": model,
                "sha256": sha256,
            }

            # ------------------------------------------------
            # Atomic replacement under the lock
            # ------------------------------------------------

            _cache[tech] = {
                "bundle": new_bundle,
                "last_checked": now,
            }

            LOGGER.info(
                "Champion activated: %s %s",
                tech.upper(),
                version,
            )

            return new_bundle

        except Exception:

            LOGGER.exception(
                "Champion refresh failed: %s",
                tech.upper(),
            )

            # ------------------------------------------------
            # Keep last known working Champion
            # ------------------------------------------------

            if cached is not None:

                cached["last_checked"] = now

                LOGGER.warning(
                    "Using cached Champion: %s %s",
                    tech.upper(),
                    cached["bundle"]["version"],
                )

                return cached["bundle"]

            # ------------------------------------------------
            # No valid model previously loaded
            # ------------------------------------------------

            raise


# ============================================================
# 7. GET LOADED CHAMPIONS
# ============================================================

def get_loaded_champions():
    """
    Return the versions and hashes of
    models currently loaded in memory.
    """

    with _lock:

        return {
            tech.upper(): {
                "version": (
                    entry["bundle"]["version"]
                ),
                "sha256": (
                    entry["bundle"]["sha256"]
                ),
            }
            for tech, entry in _cache.items()
        }


# ============================================================
# 8. CLEAR MODEL CACHE
# ============================================================

def clear_champion_cache(
    technology=None,
):
    """
    Clear the model cache.

    The next prediction will load
    the active Champion from S3.
    """

    with _lock:

        if technology is None:
            _cache.clear()

        else:
            tech = normalize_technology(
                technology
            )

            _cache.pop(
                tech,
                None,
            )
