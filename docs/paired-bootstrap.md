# Comparing two classifiers with a paired bootstrap

`src/paired_bootstrap.py` compares two sets of predictions made for the same labelled rows. It reports the difference in accuracy and macro F1 with a 95% percentile interval. It needs only labels and predictions, so it does not train or load a model.

## Why two accuracy values are not enough

Take 100 rows where model A scores 0.90 and model B scores 0.88. Both of these fit those numbers:

| Case | Only A correct | Only B correct | Difference |
| --- | --- | --- | --- |
| B makes every error A makes, plus two more | 2 | 0 | 0.02 |
| The models make no error in common | 12 | 10 | 0.02 |

The models disagree on 2 rows in the first case and 22 in the second, so the uncertainty of the difference is not the same. That information is in the row-by-row predictions and cannot be recovered from `outputs/summary.json`.

## Use

Run from `src/`:

```python
from paired_bootstrap import compare_classifiers

y_true = ["normal"] * 6 + ["dos"] * 4
model_a = ["normal"] * 6 + ["dos", "dos", "dos", "normal"]
model_b = ["normal"] * 5 + ["dos"] * 3 + ["normal"] * 2

result = compare_classifiers(y_true, model_a, model_b, ["normal", "dos"], seed=42)
print(result["accuracy"])
```

These rows are fictional. To compare real models, keep the two prediction arrays in the same row order as the labels.

## How to read the result

- **Direction:** `difference` is always A minus B. A positive value favours A. Swapping the models reverses the signs and the interval endpoints.
- **Interval:** `ci_95` holds the 2.5th and 97.5th percentiles of the resampled differences. An interval that includes 0 means this test set does not clearly separate the models. It does not show that they are equal.

## Choices

- **Pairing:** each resample draws one set of row indices and scores both models on it.
- **Stratification:** rows are drawn with replacement within each true class, so each class keeps its original count.
- **Macro F1:** the plain mean of F1 over every label in the fixed list. F1 is 2TP / (true count + predicted count). If that denominator is zero, F1 is 0.
- **Absent classes:** a label with no true rows stays in the average with F1 of 0, which matches scikit-learn with `labels=` and `zero_division=0`. It lowers both scores and shrinks the macro F1 difference, so list only the labels you mean to average.
- **Memory:** resamples are scored one at a time. Only the two differences from each are kept.

## Assumptions and limits

- Rows within a class are treated as independent. Network records from the same host, session or attack burst are often correlated, and then the interval is too narrow. Resampling whole groups would be needed, and this function does not do that.
- Class proportions are fixed at those of the test set. The interval does not cover a change in traffic mix.
- A class with very few rows can only repeat those rows, so its part of the macro F1 interval is unreliable.
- The interval covers the choice of test rows only. It does not cover retraining with another seed or training set, or attacks unlike those in the test set.
