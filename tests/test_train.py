
"""Tests for benchmark environment metadata."""

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import train


def test_save_environment_metadata(tmp_path):
    """Metadata should be valid JSON with the required version fields."""
    train.save_environment_metadata(tmp_path)

    metadata_path = tmp_path / "metadata.json"

    assert metadata_path.exists()

    with open(metadata_path, "r") as fh:
        metadata = json.load(fh)

    expected_keys = {
        "python",
        "numpy",
        "pandas",
        "scikit_learn",
        "joblib",
    }

    assert set(metadata.keys()) == expected_keys
    assert all(isinstance(version, str) for version in metadata.values())
    assert all(metadata.values())
