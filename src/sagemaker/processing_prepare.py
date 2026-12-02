
import argparse
import sys
from pathlib import Path


# ============================================================
# 1. IMPORT DE LA PREPARATION
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

PREPARE_MODULE_DIR = Path(
    "/opt/ml/processing/prepare_module"
)

FEATURES_MODULE_DIR = Path(
    "/opt/ml/processing/features_module"
)

# Compatible avec PyCharm et SageMaker.
for directory in [
    CURRENT_DIR,
    PREPARE_MODULE_DIR,
    FEATURES_MODULE_DIR,
]:
    if directory.is_dir():
        sys.path.insert(0, str(directory))

from prepare_data import prepare_data


# ============================================================
# 2. ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="SageMaker LTE/NR data preparation"
    )

    parser.add_argument(
        "--technology",
        choices=["lte", "nr"],
        required=True,
    )

    parser.add_argument(
        "--input-file",
        default="/opt/ml/processing/input/radio_clean.csv",
    )

    parser.add_argument(
        "--output-dir",
        default="/opt/ml/processing/output",
    )

    parser.add_argument(
        "--split-mode",
        choices=["historical", "dynamic"],
        default="historical",
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
    )

    return parser.parse_args()


# ============================================================
# 3. RESOLUTION AUTOMATIQUE DU FICHIER CSV
# ============================================================

def resolve_input_file(input_file):
    """
    Resolve the input CSV file for local execution
    and SageMaker Processing jobs.

    Supported cases:
    - Exact CSV file path
    - Directory containing exactly one CSV
    - Missing default filename with one CSV in its parent

    Multiple CSV files are rejected to prevent
    accidental selection of an incorrect dataset.
    """

    path = Path(input_file)

    # Case 1: exact CSV file exists
    if path.is_file():

        if path.suffix.lower() != ".csv":
            raise ValueError(
                f"Input file must be CSV: {path}"
            )

        return str(path)

    # Case 2: input path is a directory
    if path.is_dir():
        search_directory = path

    # Case 3: requested filename does not exist
    else:

        search_directory = path.parent

        if not search_directory.is_dir():
            raise FileNotFoundError(
                "Input directory does not exist: "
                f"{search_directory}"
            )

    candidates = sorted(
        file
        for file in search_directory.iterdir()
        if file.is_file()
        and file.suffix.lower() == ".csv"
    )

    if len(candidates) == 0:
        raise FileNotFoundError(
            "No CSV input found in: "
            f"{search_directory}"
        )

    if len(candidates) > 1:
        raise ValueError(
            "Multiple CSV files found. "
            "Specify --input-file explicitly. "
            f"Candidates: {[str(p) for p in candidates]}"
        )

    resolved = candidates[0]

    print(
        "[INPUT RESOLUTION] "
        f"Selected CSV: {resolved}"
    )

    return str(resolved)


# ============================================================
# 4. EXECUTION
# ============================================================

def main():

    args = parse_args()

    # Validate train ratio
    if not 0 < args.train_ratio < 1:
        raise ValueError(
            "train_ratio must be between 0 and 1"
        )

    # Resolve the input file before processing
    resolved_input_file = resolve_input_file(
        args.input_file
    )

    print("=" * 60)
    print("SAGEMAKER PROCESSING - DATA PREPARATION")
    print("=" * 60)

    print(f"Technology: {args.technology}")
    print(f"Input file: {resolved_input_file}")
    print(f"Output directory: {args.output_dir}")
    print(f"Split mode: {args.split_mode}")
    print(f"Train ratio: {args.train_ratio}")

    print("-" * 60)

    # Execute the existing preparation pipeline
    prepare_data(
        technology=args.technology,
        input_file=resolved_input_file,
        output_dir=args.output_dir,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
    )

    print("-" * 60)
    print("SageMaker data preparation completed")


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
