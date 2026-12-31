# Network Traffic Classifier

Compare Random Forest and multilayer perceptron (MLP) models on **NSL-KDD** network-flow records. The project evaluates both binary classification and five-way classification. The CLI reads CSV files with 41 features per row.

[Setup](#setup) · [Results](#results) · [Limitations](#limitations) · [Contribute](CONTRIBUTING.md)

## Setup

Use Python 3.11 for a starting environment. The following commands use a POSIX shell. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
git clone https://github.com/moviii/network-traffic-classifier.git
cd network-traffic-classifier
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/classify.py --help
```

### Try the sample

Model and output paths are resolved relative to the module location, so the CLI works from any working directory. Only load trusted joblib files. If you do not trust the bundled model artifacts, train your own in a disposable checkout first.

```bash
python src/classify.py --input sample_flows.csv
```

The sample has eight rows. In the recorded run below, four were flagged. The **Attack probability** column always shows the binary model's estimated probability of the attack class, not confidence in the displayed verdict. A low percentage for a benign prediction is therefore expected. The category comes from a separate classifier.

```
Row   Verdict    Attack probability Category   Src/Dst Bytes
------------------------------------------------------------
0     benign     0.0%               normal     217/1478
1     benign     0.0%               normal     2447/0
2     benign     0.0%               normal     241/1608
3     ATTACK     96.0%              probe      0/0
4     ATTACK     100.0%             dos        0/0
5     ATTACK     100.0%             probe      0/0
6     ATTACK     91.5%              probe      1/1
7     benign     8.5%               normal     30/93

4/8 flow(s) flagged as attacks.
```

Compare the predictions with [the answer key](outputs/sample_flows_with_answers.csv). The last row illustrates a missed case. For a CSV with named columns, pass `--has-header` and use the field names in [columns.py](src/columns.py). The columns can be in any order; a missing, repeated or unknown one is reported. Raw packet captures are outside this input format.

To save the predictions, add `--output`. The console output stays the same.

```bash
python src/classify.py --input src/sample_flows.csv --output predictions.csv
```

The CSV has one line per input row, in the same order:

| Column | Meaning |
| --- | --- |
| `row` | Row number in the input, starting at 0 and not counting a header |
| `verdict` | `ATTACK` or `benign` |
| `attack_probability` | The binary model's estimated probability of the attack class, from 0 to 1. The console shows the same value as a percentage |
| `category` | Category from the separate multi-class model |

The values of the original record are not included. An existing file is replaced, but the input file is never overwritten.

### Retrain the models

From the **repository root**, review [the dataset download script](download_data.sh) and its source. The download needs Bash, curl and network access. Alternatively, place the two NSL-KDD files in `data/` yourself. Training replaces local model files and evaluation outputs.

```bash
bash download_data.sh
python src/train.py
```

Use the original train and test split of 125,973 and 22,544 rows respectively. If a model fails to load after a dependency change, retrain and evaluate with the same environment. Record package versions when comparing runs.

## Results

The table summarizes [the saved run](outputs/summary.json). Runtime depends on the machine.

The Python and library versions used for the benchmark are recorded separately in [outputs/metadata.json](outputs/metadata.json). This file contains the Python, NumPy, pandas, scikit-learn and joblib versions. The existing summary format is unchanged.

| Model | Task | Accuracy | Train time |
|---|---|---|---|
| Random Forest | Binary (benign/attack) | 76.5% | ~17s |
| MLP Neural Net | Binary (benign/attack) | 77.8% | ~22s |
| Random Forest | Multi-class (5 categories) | 73.7% | ~17s |
| MLP Neural Net | Multi-class (5 categories) | 76.2% | ~24s |

![Model comparison](outputs/model_comparison.png)

### Per-class performance (multi-class, test set)

| Category | RF Precision | RF Recall | MLP Precision | MLP Recall | Test support |
|---|---|---|---|---|---|
| normal | 0.63 | 0.97 | 0.68 | 0.93 | 9,711 |
| dos | 0.96 | 0.76 | 0.95 | 0.83 | 7,460 |
| probe | 0.85 | 0.60 | 0.68 | 0.69 | 2,421 |
| r2l | 0.81 | 0.00 | 0.84 | 0.10 | 2,885 |
| u2r | 0.33 | 0.01 | 0.81 | 0.31 | 67 |

The MLP recovered more of the rare R2L and U2R examples in this run. Both classes remain difficult. [Read the confusion matrices](docs/reading-confusion-matrices.md) to see why Random Forest recall rounds to 0.00 for R2L despite 13 correct predictions.

![Random Forest multiclass confusion matrix](outputs/rf_multiclass_confusion_matrix.png)
![MLP multiclass confusion matrix](outputs/mlp_multiclass_confusion_matrix.png)
![Relative feature importance for the binary Random Forest](outputs/rf_binary_feature_importance.png)

## Limitations

The benchmark is imbalanced and includes test patterns absent from training. Overall accuracy can obscure low recall for small classes. The recorded results describe this dataset and split only. Avoid treating a prediction as a security verdict for a production network.

## Project guide

| Path | Purpose |
| --- | --- |
| [src/preprocess.py](src/preprocess.py) | Load, encode and scale the benchmark data |
| [src/train.py](src/train.py) | Fit models and write evaluation files |
| [src/classify.py](src/classify.py) | Score an input CSV |
| [outputs](outputs/) | Review saved metrics and plots without running training |
| [models](models/) | Saved estimators, label mapping and feature order |

## Dataset citation

M. Tavallaee, E. Bagheri, W. Lu, and A. Ghorbani, "A Detailed Analysis of
the KDD CUP 99 Data Set," Submitted to Second IEEE Symposium on
Computational Intelligence for Security and Defense Applications (CISDA),
2009.

## Contributing

Browse [starter issues](https://github.com/moviii/network-traffic-classifier/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22) and read the [contribution guide](CONTRIBUTING.md). Please include a small, reproducible example and your verification results.

## License

Original project code and documentation are available under the [MIT license](LICENSE). The NSL-KDD dataset, derived data and model artifacts are outside this code license. Check their source terms before redistribution.
