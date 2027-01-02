# Network Traffic Classifier

Compare Random Forest and multilayer perceptron (MLP) models on **NSL-KDD** network-flow records. The project evaluates both binary classification and five-way classification. The CLI reads CSV files with 41 features per row.

[Setup](#setup) · [Results](#results) · [Limitations](#limitations) · [Probability Calibration](#probability-calibration) · [Contribute](CONTRIBUTING.md)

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

### Retrain the models

From the **repository root**, review [the dataset download script](download_data.sh) and its source. The download needs Bash, curl and network access. Alternatively, place the two NSL-KDD files in `data/` yourself. Training replaces local model files and evaluation outputs.

```bash
bash download_data.sh
python src/train.py
```

Use the original train and test split of 125,973 and 22