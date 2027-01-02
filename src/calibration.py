
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def _validate_inputs(y_true, y_prob, n_bins=None):
    """Validate binary labels, probabilities, and optional bin count."""

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_true.ndim != 1 or y_prob.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(y_true) == 0 or len(y_prob) == 0:
        raise ValueError("Inputs must not be empty.")

    if y_true.shape != y_prob.shape:
        raise ValueError("Labels and probabilities must have the same shape.")

    try:
        y_true = y_true.astype(float)
        y_prob = y_prob.astype(float)
    except (TypeError, ValueError):
        raise ValueError("Inputs must contain numeric values.")

    if not np.all(np.isfinite(y_true)):
        raise ValueError("Labels must contain finite values.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("Labels must contain only 0 and 1.")

    if not np.all(np.isfinite(y_prob)):
        raise ValueError("Probabilities must contain finite values.")

    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    if n_bins is not None:
        if (
            isinstance(n_bins, (bool, np.bool_))
            or not isinstance(n_bins, (int, np.integer))
            or n_bins <= 0
        ):
            raise ValueError("n_bins must be a positive integer.")

    return y_true.astype(int), y_prob


def brier_score(y_true, y_prob):
    """Calculate the Brier score for binary predictions."""

    y_true, y_prob = _validate_inputs(y_true, y_prob)

    return float(np.mean((y_prob - y_true) ** 2))



def calculate_bins(y_true, y_prob, n_bins=10):
    """Calculate calibration statistics for equal-width probability bins."""

    y_true, y_prob = _validate_inputs(y_true, y_prob, n_bins)

    bin_edges = np.arange(n_bins + 1, dtype=float) / n_bins

    # Internal boundaries belong to the bin on their right.
    bin_indices = np.searchsorted(
        bin_edges[1:-1], y_prob, side="right"
    )

    results = []

    for i in range(n_bins):
        mask = bin_indices == i
        count = int(np.sum(mask))

        results.append({
            "bin_lower": float(bin_edges[i]),
            "bin_upper": float(bin_edges[i + 1]),
            "count": count,
            "mean_predicted_probability": (
                float(np.mean(y_prob[mask])) if count else None
            ),
            "observed_positive_rate": (
                float(np.mean(y_true[mask])) if count else None
            ),
        })

    return results



import matplotlib.pyplot as plt


def plot_reliability_diagram(bin_results, output_path):
    """Plot and save a reliability diagram."""

    populated_bins = [
        item for item in bin_results if item["count"] > 0
    ]

    mean_probabilities = [
        item["mean_predicted_probability"] for item in populated_bins
    ]

    observed_rates = [
        item["observed_positive_rate"] for item in populated_bins
    ]

    counts = [
        item["count"] for item in populated_bins
    ]

    plt.figure(figsize=(7, 6))

    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.scatter(
        mean_probabilities,
        observed_rates,
        s=[max(30, count * 20) for count in counts],
        label="Model calibration"
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title("Reliability Diagram")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_calibration(y_true, y_prob, output_dir, n_bins=10):
    """Evaluate binary probability calibration and save aggregate outputs."""

    y_true, y_prob = _validate_inputs(y_true, y_prob, n_bins)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    score = brier_score(y_true, y_prob)
    bin_results = calculate_bins(y_true, y_prob, n_bins)

    report = {
        "brier_score": score,
        "sample_count": int(len(y_true)),
        "bin_count": n_bins,
        "bins": bin_results,
    }

    json_path = output_dir / "calibration_report.json"
    figure_path = output_dir / "reliability_diagram.png"

    json_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    plot_reliability_diagram(bin_results, figure_path)

    # Text equivalent of the reliability diagram.
    print(f"Brier score: {score:.6f}")
    print(f"Total samples: {len(y_true)}")
    print("\nCalibration bin summary:")
    print("Bin       Count   Mean probability   Observed rate")

    for item in bin_results:
        mean_prob = item["mean_predicted_probability"]
        observed = item["observed_positive_rate"]

        mean_text = "N/A" if mean_prob is None else f"{mean_prob:.4f}"
        observed_text = "N/A" if observed is None else f"{observed:.4f}"

        print(
            f"{item['bin_lower']:.2f}-{item['bin_upper']:.2f}   "
            f"{item['count']:5d}   {mean_text:>16}   {observed_text:>14}"
        )

    return report
