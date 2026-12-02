"""Build a Lambda Python 3.12 x86-64 bundle on Windows or Linux."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HANDLERS = (
    "lambda_function.py", "validate_incoming_batch.py", "simulation_workflow.py",
    "comparison_handler.py", "promotion_handler.py", "preprod_http.py",
)
FILES = {
    "src/feature_engineering.py", "src/inference.py", "src/kpi_store.py",
    "src/prediction_store.py", "src/api/main.py", "src/api/schemas.py",
    "src/api/champion_loader.py", "src/sagemaker/prepare_data.py",
    "src/sagemaker/compare_simulation_completion.py",
    "src/sagemaker/compare_zenodo_holdout.py",
    "src/sagemaker/compare_registered_versions.py",
    "src/sagemaker/orchestrator_simulation.py",
    "src/sagemaker/simulation_promotion.py",
    "src/sagemaker/validate_incoming_batch.py",
    "configs/lte_selected_features.json", "configs/nr_selected_features.json",
}
LIMIT = 250 * 1024**2


def build(destination, wheel_directory):
    subprocess.run([
        sys.executable, "-m", "pip", "download", "--only-binary=:all:",
        "--platform", "manylinux_2_28_x86_64", "--platform", "manylinux_2_27_x86_64",
        "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64",
        "--implementation", "cp", "--python-version", "3.12",
        "--requirement", str(HERE / "requirements-lambda.txt"), "--dest", str(wheel_directory),
    ], check=True)
    used = set()
    with ZipFile(destination, "w") as bundle:
        def write(name, data):
            if name in used:
                raise ValueError(f"Duplicate Lambda entry: {name}")
            used.add(name)
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, data)
        for name in sorted(FILES):
            write(name, (ROOT / name).read_bytes())
        for name in HANDLERS:
            path = ("src/sagemaker" if name == "validate_incoming_batch.py" else "lambda_v4")
            write(name, (ROOT / path / name).read_bytes())
        for wheel in sorted(wheel_directory.glob("*.whl")):
            with ZipFile(wheel) as source:
                for name in sorted(source.namelist()):
                    parts = name.split("/")
                    if (
                        name.endswith("/") or ".data" in parts[0]
                        or {"tests", "__pycache__"}.intersection(parts)
                    ):
                        continue
                    write(name, source.read(name))
        size = sum(entry.file_size for entry in bundle.infolist())
        if size >= LIMIT:
            raise ValueError(f"Lambda bundle exceeds the uncompressed limit: {size} bytes")
        print(f"Uncompressed bundle: {size / 1024**2:.1f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        bundle = Path(directory) / "bundle.zip"
        wheels = Path(directory) / "wheels"
        build(bundle, wheels)
        import shutil
        shutil.copyfile(bundle, output)
    print(output)


if __name__ == "__main__":
    main()
