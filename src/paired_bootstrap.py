"""
paired_bootstrap.py — Compare two classifiers on the same labelled rows.

Every difference is model A minus model B, so a positive value favours A.
Each resample draws one set of row indices and scores both models on it, which
keeps the pairing. Rows are drawn separately within each true class, so class
counts stay fixed. See docs/paired-bootstrap.md for assumptions and limits.

This module needs only saved labels and predictions. It does not train or load
a model.
"""

import numpy as np

CONFIDENCE_PERCENTILES = (2.5, 97.5)


def _encode(values, name, index):
    """Return label positions for a 1-D array, rejecting unknown labels."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    items = array.tolist()
    unknown = {item for item in items if item not in index}
    if unknown:
        raise ValueError(f"{name} has values outside labels: {sorted(map(repr, unknown))}")
    return np.array([index[item] for item in items], dtype=np.int64)


def _scores(y_true, y_pred, n_labels):
    """Return accuracy and macro F1 for encoded labels.

    F1 is 2*TP / (true count + predicted count). A label with no true and no
    predicted rows has a zero denominator and scores 0. Every label counts in
    the macro average, including one absent from y_true.
    """
    hits = np.bincount(y_true[y_true == y_pred], minlength=n_labels)
    totals = np.bincount(y_true, minlength=n_labels) + np.bincount(y_pred, minlength=n_labels)
    f1 = np.divide(2 * hits, totals, out=np.zeros(n_labels), where=totals > 0)
    return np.array([hits.sum() / len(y_true), f1.mean()])


def compare_classifiers(y_true, pred_a, pred_b, labels, *, seed, n_resamples=2000):
    """Return A minus B for accuracy and macro F1 with 95% percentile intervals.

    Resamples are scored one at a time, so memory grows with the number of rows
    plus the number of resamples, not with their product.
    """
    labels = list(labels)
    if not labels:
        raise ValueError("labels must not be empty")
    index = {label: position for position, label in enumerate(labels)}
    if len(index) != len(labels):
        raise ValueError("labels must not contain duplicates")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)):
        raise TypeError("n_resamples must be an integer")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")

    truth = _encode(y_true, "y_true", index)
    first = _encode(pred_a, "pred_a", index)
    second = _encode(pred_b, "pred_b", index)
    if not len(truth) == len(first) == len(second):
        raise ValueError(
            "y_true, pred_a and pred_b must have the same length, "
            f"got {len(truth)}, {len(first)} and {len(second)}"
        )
    if len(truth) == 0:
        raise ValueError("inputs must not be empty")

    n_labels = len(labels)
    observed_a = _scores(truth, first, n_labels)
    observed_b = _scores(truth, second, n_labels)

    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(truth == code) for code in np.unique(truth)]
    differences = np.empty((n_resamples, 2))
    for i in range(n_resamples):
        rows = np.concatenate([rng.choice(rows_in_class, len(rows_in_class))
                               for rows_in_class in strata])
        sample = truth[rows]
        differences[i] = (
            _scores(sample, first[rows], n_labels) - _scores(sample, second[rows], n_labels)
        )

    lower, upper = np.percentile(differences, CONFIDENCE_PERCENTILES, axis=0)
    result = {"n_rows": len(truth), "n_resamples": int(n_resamples), "seed": seed}
    for column, metric in enumerate(("accuracy", "macro_f1")):
        result[metric] = {
            "model_a": float(observed_a[column]),
            "model_b": float(observed_b[column]),
            "difference": float(observed_a[column] - observed_b[column]),
            "ci_95": [float(lower[column]), float(upper[column])],
        }
    return result
