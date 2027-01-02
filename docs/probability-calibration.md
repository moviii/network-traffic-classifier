
# Binary Probability Calibration

## Overview

The calibration evaluator measures how closely predicted probabilities
match observed positive-class frequencies.

It accepts binary ground-truth labels and positive-class probabilities
directly. It does not require model training or access to raw traffic data.

## Usage

```python
from calibration import evaluate_calibration

y_true = [0, 1, 0, 1, 1, 0]
y_prob = [0.05, 0.25, 0.45, 0.65, 0.85, 0.95]

report = evaluate_calibration(
    y_true,
    y_prob,
    output_dir="calibration_output",
    n_bins=5,
)
```

The output directory contains:

- `calibration_report.json`: aggregate calibration statistics.
- `reliability_diagram.png`: reliability diagram.

## Brier Score

The Brier score is the mean squared difference between predicted
probabilities and binary ground-truth labels.

\[
BS = \frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)^2
\]

A lower score indicates better probabilistic accuracy.
A score of zero represents perfect predictions.

## Probability Bins

The evaluator uses equal-width bins across the probability interval [0, 1].

For five bins:

- [0.0, 0.2)
- [0.2, 0.4)
- [0.4, 0.6)
- [0.6, 0.8)
- [0.8, 1.0]

Internal boundaries belong to the bin on their right.
The final bin includes probability 1. Empty bins are reported with
a count of zero and null statistics.

## Interpreting the Reliability Diagram

The diagonal represents perfect calibration.

Points above the diagonal indicate that the observed positive rate
is higher than the mean predicted probability.

Points below the diagonal indicate that the observed positive rate
is lower than the mean predicted probability.

## Class Imbalance

Class imbalance can affect interpretation of calibration results.
When positive examples are rare, observed positive rates may be
unstable, particularly in bins containing few samples.

The Brier score also depends on the distribution of positive and
negative examples. It should not be interpreted as a standalone
measure of model quality.

## Small Bin Counts

Bins containing very few samples can produce noisy observed rates.
A bin with one sample cannot provide a reliable estimate of the
model's calibration in that probability range.

Always inspect bin counts alongside the reliability diagram.
Consider using more evaluation samples or fewer bins when counts
are too small.

## Example Results

Using six synthetic samples and five probability bins:

**Brier score:** 0.3025

| Probability bin | Count | Mean predicted probability | Observed positive rate |
|---|---:|---:|---:|
| [0.0, 0.2) | 1 | 0.05 | 0.00 |
| [0.2, 0.4) | 1 | 0.25 | 1.00 |
| [0.4, 0.6) | 1 | 0.45 | 0.00 |
| [0.6, 0.8) | 1 | 0.65 | 1.00 |
| [0.8, 1.0] | 2 | 0.90 | 0.50 |

The example uses synthetic data and is intended to demonstrate
the evaluator, not measure real model performance.

![Reliability diagram generated from six synthetic samples](images/probability-calibration-example.png)
