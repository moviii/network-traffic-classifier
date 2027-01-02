
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from calibration import (
    _validate_inputs,
    brier_score,
    calculate_bins,
    plot_reliability_diagram,
    evaluate_calibration,
)


def test_perfect_predictions():
    assert brier_score([0, 1], [0.0, 1.0]) == 0.0


def test_brier_score_matches_sklearn():
    y_true = [0, 1, 0, 1]
    y_prob = [0.1, 0.9, 0.2, 0.8]

    assert brier_score(y_true, y_prob) == pytest.approx(
        brier_score_loss(y_true, y_prob)
    )


def test_constant_probability():
    bins = calculate_bins([0, 1, 0, 1], [0.5] * 4, n_bins=5)

    assert sum(item["count"] for item in bins) == 4
    assert bins[2]["count"] == 4


def test_exact_bin_boundaries():
    bins = calculate_bins(
        [0, 1, 0, 1, 1, 0],
        [0, 0.2, 0.4, 0.6, 0.8, 1],
        n_bins=5,
    )

    assert [item["count"] for item in bins] == [1, 1, 1, 1, 2]
    assert sum(item["count"] for item in bins) == 6


def test_empty_bins_are_reported():
    bins = calculate_bins([0, 1], [0.1, 0.9], n_bins=5)

    assert bins[2]["count"] == 0
    assert bins[2]["mean_predicted_probability"] is None
    assert bins[2]["observed_positive_rate"] is None


@pytest.mark.parametrize(
    "y_true, y_prob",
    [
        ([], []),
        ([0, 1], [0.5]),
        ([0, 2], [0.2, 0.8]),
        ([0, 1], [-0.1, 0.8]),
        ([0, 1], [0.2, 1.1]),
        ([0, 1], [0.2, np.nan]),
        ([0, 1], [0.2, np.inf]),
        ([[0, 1]], [[0.2, 0.8]]),
    ],
)
def test_invalid_inputs_are_rejected(y_true, y_prob):
    with pytest.raises(ValueError):
        _validate_inputs(y_true, y_prob)


@pytest.mark.parametrize("n_bins", [0, -1, 1.5, True])
def test_invalid_bin_count_is_rejected(n_bins):
    with pytest.raises(ValueError):
        calculate_bins([0, 1], [0.2, 0.8], n_bins)


def test_reliability_diagram_is_saved(tmp_path):
    bins = calculate_bins([0, 1], [0.2, 0.8], n_bins=5)
    output = tmp_path / "diagram.png"

    plot_reliability_diagram(bins, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_evaluation_saves_aggregate_outputs(tmp_path):
    report = evaluate_calibration(
        [0, 1, 0, 1],
        [0.1, 0.9, 0.2, 0.8],
        tmp_path,
        n_bins=5,
    )

    json_path = tmp_path / "calibration_report.json"
    image_path = tmp_path / "reliability_diagram.png"

    assert json_path.exists()
    assert image_path.exists()

    saved = json.loads(json_path.read_text(encoding="utf-8"))

    assert saved["sample_count"] == 4
    assert saved["brier_score"] == pytest.approx(0.025)
    assert saved == report
