"""Tests for the paired bootstrap comparison, using small fictional arrays."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import paired_bootstrap
from paired_bootstrap import compare_classifiers

LABELS = ["normal", "dos", "probe", "r2l", "u2r"]
METRICS = ("accuracy", "macro_f1")


def imbalanced_case():
    """Return 200 imbalanced labels and two imperfect prediction arrays."""
    rng = np.random.default_rng(7)
    y_true = np.repeat(LABELS, [120, 50, 20, 8, 2])
    pred_a = np.where(rng.random(200) < 0.15, rng.choice(LABELS, 200), y_true)
    pred_b = np.where(rng.random(200) < 0.40, rng.choice(LABELS, 200), y_true)
    return y_true, pred_a, pred_b


def test_identical_predictions_give_zero_width_intervals():
    y_true, pred_a, _ = imbalanced_case()
    result = compare_classifiers(y_true, pred_a, pred_a, LABELS, seed=1, n_resamples=50)
    for metric in METRICS:
        assert result[metric]["difference"] == 0.0
        assert result[metric]["ci_95"] == [0.0, 0.0]


def test_swapping_models_reverses_signs_and_endpoints():
    y_true, pred_a, pred_b = imbalanced_case()
    forward = compare_classifiers(y_true, pred_a, pred_b, LABELS, seed=3, n_resamples=200)
    swapped = compare_classifiers(y_true, pred_b, pred_a, LABELS, seed=3, n_resamples=200)
    for metric in METRICS:
        lower, upper = forward[metric]["ci_95"]
        assert lower < upper
        assert swapped[metric]["difference"] == pytest.approx(-forward[metric]["difference"])
        assert swapped[metric]["ci_95"] == pytest.approx([-upper, -lower])


def test_interval_is_positive_when_model_a_is_clearly_better():
    y_true = [0] * 50 + [1] * 50
    result = compare_classifiers(y_true, y_true, [0, 1] * 50, [0, 1], seed=0, n_resamples=200)
    for metric in METRICS:
        lower, upper = result[metric]["ci_95"]
        assert 0 < lower <= result[metric]["difference"] <= upper


def test_point_estimates_match_scikit_learn():
    y_true, pred_a, pred_b = imbalanced_case()
    result = compare_classifiers(y_true, pred_a, pred_b, LABELS, seed=0, n_resamples=1)
    for key, pred in (("model_a", pred_a), ("model_b", pred_b)):
        macro = f1_score(y_true, pred, labels=LABELS, average="macro", zero_division=0)
        assert result["accuracy"][key] == pytest.approx(accuracy_score(y_true, pred))
        assert result["macro_f1"][key] == pytest.approx(macro)
    assert result["accuracy"]["difference"] > 0


def test_absent_class_scores_zero_and_stays_in_the_average():
    y_true = ["normal", "normal", "dos", "dos"]
    result = compare_classifiers(
        y_true, y_true, ["normal", "normal", "dos", "u2r"], LABELS, seed=0, n_resamples=20
    )
    assert result["macro_f1"]["model_a"] == pytest.approx(2 / 5)
    assert result["macro_f1"]["model_b"] == pytest.approx((1 + 2 / 3) / 5)


def test_resamples_are_paired_and_stratified(monkeypatch):
    """Both models must be scored on the same rows, with class counts unchanged."""
    y_true = np.array([0] * 6 + [1] * 3)
    rows_a = np.arange(9) % 2
    calls = []
    original = paired_bootstrap._scores

    def record(truth, pred, n_labels):
        calls.append((truth.copy(), pred.copy()))
        return original(truth, pred, n_labels)

    monkeypatch.setattr(paired_bootstrap, "_scores", record)
    compare_classifiers(y_true, rows_a, 1 - rows_a, [0, 1], seed=5, n_resamples=10)

    resamples = calls[2:]
    assert len(resamples) == 20
    for (truth_a, pred_a), (truth_b, pred_b) in zip(resamples[::2], resamples[1::2]):
        assert np.bincount(truth_a).tolist() == [6, 3]
        assert np.array_equal(truth_a, truth_b)
        assert np.array_equal(pred_a, 1 - pred_b)


def test_same_seed_repeats_the_result():
    args = (*imbalanced_case(), LABELS)
    first = compare_classifiers(*args, seed=11, n_resamples=100)
    assert first == compare_classifiers(*args, seed=11, n_resamples=100)
    assert first != compare_classifiers(*args, seed=12, n_resamples=100)


@pytest.mark.parametrize(
    "y_true, pred_a, pred_b, labels, message",
    [
        ([], [], [], [0, 1], "must not be empty"),
        ([0, 1], [0], [0, 1], [0, 1], "same length"),
        ([[0], [1]], [0, 1], [0, 1], [0, 1], "y_true must be one-dimensional"),
        ([0, 2], [0, 1], [0, 1], [0, 1], "y_true has values outside labels"),
        ([0, 1], [0, 1], [0, 2], [0, 1], "pred_b has values outside labels"),
        ([0, 1], [0, 1], [0, 1], [], "labels must not be empty"),
        ([0, 1], [0, 1], [0, 1], [0, 1, 1], "duplicates"),
    ],
)
def test_invalid_inputs_are_rejected(y_true, pred_a, pred_b, labels, message):
    with pytest.raises(ValueError, match=message):
        compare_classifiers(y_true, pred_a, pred_b, labels, seed=0)


def test_invalid_resample_count_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        compare_classifiers([0], [0], [0], [0], seed=0, n_resamples=0)
    with pytest.raises(TypeError, match="integer"):
        compare_classifiers([0], [0], [0], [0], seed=0, n_resamples=10.5)
