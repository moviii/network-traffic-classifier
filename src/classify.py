"""
classify.py — CLI demo: score network flow records with the trained models.

Takes a CSV of NSL-KDD-schema flow records (the same 41 raw columns used
for training, no label/difficulty column needed) and prints a per-row
classification: benign vs. attack, plus the predicted attack category
and the binary model's estimated attack probability.

Usage:
    python classify.py --input sample_flows.csv
    python classify.py --input sample_flows.csv --model multiclass
    python classify.py --input sample_flows.csv --output predictions.csv
"""

import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import os
import pandas as pd

from columns import CATEGORICAL_COLUMNS, COLUMN_NAMES

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "models"
)

# Raw feature columns only (no label/difficulty — those aren't present
# in a real unlabeled capture, which is what this script simulates).
RAW_FEATURE_COLUMNS = COLUMN_NAMES[:-2]


class InputFileError(Exception):
    """Raised when the user-supplied input CSV cannot be read, has the wrong columns or contains no rows."""


class OutputFileError(Exception):
    """Raised when the prediction CSV cannot be written to the requested path."""


def _is_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def select_named_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Check the header names and return the 41 raw columns in the expected order.

    The label and difficulty columns of a labeled file are accepted and left out.
    """
    repeated, unknown = [], []
    for position, name in enumerate(df.columns, start=1):
        # pandas renames the second "flag" column to "flag.1"
        original = re.sub(r"\.\d+$", "", str(name))
        if name in COLUMN_NAMES:
            continue
        if original in COLUMN_NAMES:
            repeated.append(original)
        else:
            unknown.append(str(position))
    missing = [name for name in RAW_FEATURE_COLUMNS if name not in df.columns]

    if len(missing) == len(RAW_FEATURE_COLUMNS):
        raise InputFileError(
            "The first row has none of the expected column names. "
            "Leave out --has-header if the file has no header row, or use the names in src/columns.py."
        )
    problems = []
    if missing:
        problems.append(f"missing: {', '.join(missing)}")
    if repeated:
        problems.append(f"repeated: {', '.join(dict.fromkeys(repeated))}")
    if unknown:
        # Only positions, because an unknown name could be traffic data.
        problems.append(f"unknown names at column {', '.join(unknown)}")
    if problems:
        raise InputFileError(
            f"The header does not match the {len(RAW_FEATURE_COLUMNS)} expected columns "
            f"({'; '.join(problems)}). Use the names in src/columns.py."
        )
    return df[RAW_FEATURE_COLUMNS]


def load_input_csv(input_path: str, has_header: bool) -> pd.DataFrame:
    """Validate and read the input CSV before loading model artifacts."""
    if not input_path or not input_path.strip():
        raise InputFileError(
            "Input path is empty. Pass the path to a CSV file with --input."
        )

    path = Path(input_path)
    try:
        if has_header:
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(path, header=None, names=RAW_FEATURE_COLUMNS)
    except FileNotFoundError as exc:
        raise InputFileError(
            f"Input file not found: {input_path}. "
            "Check the --input path and verify the file exists."
        ) from exc
    except IsADirectoryError as exc:
        raise InputFileError(
            f"Input path is a directory, not a CSV file: {input_path}. "
            "Pass the path to a CSV file with --input."
        ) from exc
    except PermissionError as exc:
        if _is_directory(path):
            raise InputFileError(
                f"Input path is a directory, not a CSV file: {input_path}. "
                "Pass the path to a CSV file with --input."
            ) from exc
        raise InputFileError(
            f"Input file is not readable (permission denied): {input_path}. "
            "Check the file permissions and try again."
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise InputFileError(
            f"Input file is empty: {input_path}. "
            "Provide a CSV file with at least one network flow record."
        ) from exc
    except OSError as exc:
        raise InputFileError(
            f"Could not read input file {input_path}: {exc.strerror or exc}. "
            "Verify the path points to a readable CSV file."
        ) from exc

    if has_header:
        df = select_named_columns(df)
    if df.empty:
        raise InputFileError(
            f"Input file is empty (contains no flow records): {input_path}. "
            "Add at least one data row (not just a header) and try again."
        )
    return df


def check_output_path(output_path: str, input_path: str) -> None:
    """Refuse an unusable output path before the models are loaded."""
    if not output_path.strip():
        raise OutputFileError("Output path is empty. Pass the path of a CSV file with --output.")

    path = Path(output_path)
    if _is_directory(path):
        raise OutputFileError(
            f"Output path is a directory, not a CSV file: {output_path}. Add a file name."
        )
    if not _is_directory(path.parent):
        raise OutputFileError(
            f"Output folder not found: {path.parent}. Create it first or choose another --output path."
        )
    # samefile also catches links and different spellings of the same path.
    if path.exists() and os.path.samefile(path, input_path):
        raise OutputFileError(
            f"Output path is the input file: {output_path}. Choose another --output path."
        )


def write_predictions(output_path: str, predictions: pd.DataFrame) -> None:
    """Write one line per input row, without the values of the original record."""
    try:
        predictions.to_csv(output_path, index=False)
    except OSError as exc:
        raise OutputFileError(
            f"Could not write output file {output_path}: {exc.strerror or exc}."
        ) from exc


def load_artifacts():
    scaler = joblib.load(f"{MODELS_DIR}/scaler.joblib")
    with open(f"{MODELS_DIR}/feature_names.json") as fh:
        feature_names = json.load(fh)
    rf_bin = joblib.load(f"{MODELS_DIR}/rf_binary.joblib")
    rf_cat = joblib.load(f"{MODELS_DIR}/rf_multiclass.joblib")
    label_encoder = joblib.load(f"{MODELS_DIR}/multiclass_label_encoder.joblib")
    return scaler, feature_names, rf_bin, rf_cat, label_encoder


def prepare_features(df: pd.DataFrame, feature_names, scaler):
    """One-hot encode + align + scale a raw flow DataFrame to match training features."""
    encoded = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS)
    # Align to the exact training feature set (missing cols -> 0, extras dropped)
    encoded = encoded.reindex(columns=feature_names, fill_value=0)
    X = scaler.transform(encoded.values.astype(float))
    return X


def main():
    parser = argparse.ArgumentParser(description="Classify network flow records for intrusion detection.")
    parser.add_argument("--input", required=True, help="CSV of flow records (NSL-KDD raw schema, no header).")
    parser.add_argument("--has-header", action="store_true", help="Set if the CSV already has a header row.")
    parser.add_argument(
        "--output",
        help="Also write the predictions to this CSV file. An existing file is replaced.",
    )
    args = parser.parse_args()

    try:
        df = load_input_csv(args.input, args.has_header)
        if args.output is not None:
            check_output_path(args.output, args.input)
    except (InputFileError, OutputFileError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    scaler, feature_names, rf_bin, rf_cat, label_encoder = load_artifacts()

    X = prepare_features(df, feature_names, scaler)

    bin_pred = rf_bin.predict(X)
    bin_proba = rf_bin.predict_proba(X)[:, 1]  # probability of "attack"

    cat_pred_enc = rf_cat.predict(X)
    cat_pred = label_encoder.inverse_transform(
        label_encoder.transform(cat_pred_enc)  # no-op if already strings; kept for safety
    ) if cat_pred_enc.dtype.kind in "iu" else cat_pred_enc

    probability_heading = "Attack probability"
    probability_width = len(probability_heading)
    header = (
        f"{'Row':<5} {'Verdict':<10} {probability_heading:<{probability_width}} "
        f"{'Category':<10} {'Src/Dst Bytes'}"
    )
    print(header)
    print("-" * len(header))
    for i in range(len(df)):
        verdict = "ATTACK" if bin_pred[i] == 1 else "benign"
        attack_probability = f"{bin_proba[i]*100:.1f}%"
        category = cat_pred[i]
        src_dst = f"{df.iloc[i]['src_bytes']}/{df.iloc[i]['dst_bytes']}"
        print(
            f"{i:<5} {verdict:<10} {attack_probability:<{probability_width}} "
            f"{category:<10} {src_dst}"
        )

    n_attacks = int(bin_pred.sum())
    print(f"\n{n_attacks}/{len(df)} flow(s) flagged as attacks.")

    if args.output is not None:
        predictions = pd.DataFrame({
            "row": range(len(df)),
            "verdict": ["ATTACK" if pred == 1 else "benign" for pred in bin_pred],
            "attack_probability": bin_proba,
            "category": cat_pred,
        })
        try:
            write_predictions(args.output, predictions)
        except OutputFileError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
