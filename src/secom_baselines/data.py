"""Download and validate the original UCI SECOM text files."""

import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SOURCE_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
RAW_FILES = ("secom.data", "secom_labels.data", "secom.names")


def sha256_file(path: Path) -> str:
    """Hash a file without loading the full raw dataset into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_fingerprints(raw_dir: Path, manifest: dict) -> None:
    """Reject missing or altered original UCI files."""

    if set(manifest.get("files", {})) != set(RAW_FILES):
        raise ValueError("Data manifest must list exactly the three original SECOM files")

    for name in RAW_FILES:
        path = raw_dir / name

        if not path.is_file():
            raise ValueError(f"Missing original SECOM file: {path}")

        actual = sha256_file(path)
        expected = manifest["files"][name]

        if actual != expected:
            raise ValueError(f"SECOM fingerprint mismatch for {name}: expected {expected}, got {actual}")


def load_verified_data(raw_dir: Path, manifest_path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Verify original bytes and declared dataset characteristics before use."""

    manifest = json.loads(manifest_path.read_text())

    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported SECOM data manifest version")

    validate_fingerprints(raw_dir, manifest)
    features, target, timestamps = load_data(raw_dir)

    expected_labels = manifest.get("labels")
    actual_labels = {
        "pass_0": int((target == 0).sum()),
        "fail_1": int((target == 1).sum()),
    }

    expected_shape = (
        manifest.get("observations"),
        manifest.get("numeric_predictors"),
    )

    if features.shape != expected_shape:
        raise ValueError("SECOM shape does not match data manifest")

    if actual_labels != expected_labels:
        raise ValueError(f"SECOM label distribution does not match data manifest: {actual_labels}")

    return features, target, timestamps, manifest


def download_raw(raw_dir: Path) -> None:
    """Fetch the UCI archive and extract only the three original named files."""

    raw_dir.mkdir(parents=True, exist_ok=True)

    if all((raw_dir / name).exists() for name in RAW_FILES):
        return

    with urlopen(SOURCE_URL, timeout=60) as response:
        archive_bytes = response.read()

    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        for name in RAW_FILES:
            matches = [item for item in archive.namelist() if Path(item).name == name]

            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} in UCI archive")

            (raw_dir / name).write_bytes(archive.read(matches[0]))


def load_data(raw_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return numeric predictors, binary fail target, and untouched timestamp strings."""

    features = pd.read_csv(raw_dir / "secom.data", sep=r"\s+", header=None, dtype=float)
    labels = pd.read_csv(raw_dir / "secom_labels.data", sep=r"\s+", header=None)

    if features.shape != (1567, 590):
        raise ValueError(f"Expected 1567 x 590 predictors, got {features.shape}")

    if labels.shape != (1567, 2):
        raise ValueError(f"Expected label and quoted timestamp columns, got {labels.shape}")

    numeric_values = features.to_numpy(dtype=float)
    observed_values = numeric_values[~features.isna().to_numpy()]

    if not np.isfinite(observed_values).all():
        raise ValueError("Predictors contain non-finite values other than NaN")

    if not features.isna().any().any():
        raise ValueError("Expected missing predictor values")

    if set(labels.iloc[:, 0].unique()) != {-1, 1}:
        raise ValueError("Expected original labels -1 and +1")

    if labels.iloc[:, 1].isna().any():
        raise ValueError("Timestamps contain missing values")

    target = labels.iloc[:, 0].eq(1).astype(int).rename("fail")
    timestamps = labels.iloc[:, 1].astype(str).rename("timestamp")
    features.columns = [f"sensor_{i:03d}" for i in range(590)]

    return features, target, timestamps
