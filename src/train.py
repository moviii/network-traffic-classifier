"""
train.py — Train and evaluate models for NSL-KDD network intrusion detection.

Trains two model families for comparison, on two target formulations:
  1. Random Forest  (tree-based baseline, fast, gives feature importance)
  2. MLP neural net (feedforward NN, deep-learning comparison point)

Target formulations:
  - Binary:      normal vs. attack
  - Multi-class: normal / dos / probe / r2l / u2r

Outputs:
  - Trained models saved to ../models/
  - Metrics, confusion matrices, feature importance saved to ../outputs/
"""

import json
import time
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support,
)

from preprocess import load_dataset

MODELS_DIR = "../models"
OUTPUTS_DIR = "../outputs"


def save_environment_metadata(output_dir):
    """Save library and Python versions used for the benchmark."""
    metadata = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    metadata_path = Path(output_dir) / "metadata.json"

    with open(metadata_path, "w") as fh:
        json.dump(metadata, fh, indent=2)


def evaluate(y_true, y_pred, labels, title, out_prefix):
    """Compute metrics, print a report, save confusion matrix + JSON metrics."""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    print(f"Accuracy: {acc:.4f}\n")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    metrics = {
        "accuracy": acc,
        "per_class": {
            str(lbl): {
                "precision": float(p), "recall": float(r),
                "f1": float(f), "support": int(s),
            }
            for lbl, p, r, f, s in zip(labels, precision, recall, f1, support)
        },
    }
    with open(f"{OUTPUTS_DIR}/{out_prefix}_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/{out_prefix}_confusion_matrix.png", dpi=120)
    plt.close()

    return metrics


def plot_feature_importance(model, feature_names, out_prefix, top_n=20):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in idx]
    top_values = importances[idx]

    plt.figure(figsize=(8, 8))
    sns.barplot(x=top_values, y=top_features, color="#4C72B0")
    plt.title(f"Top {top_n} Feature Importances — Random Forest")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/{out_prefix}_feature_importance.png", dpi=120)
    plt.close()

    return dict(zip(top_features, top_values.tolist()))


def main():
    print("Loading and preprocessing NSL-KDD dataset...")
    data = load_dataset("../data/KDDTrain+.txt", "../data/KDDTest+.txt")
    X_train, X_test = data["X_train"], data["X_test"]
    feature_names = data["feature_names"]

    summary = {}

    # ------------------------------------------------------------------
    # BINARY CLASSIFICATION: normal vs attack
    # ------------------------------------------------------------------
    y_train_bin, y_test_bin = data["y_train_bin"], data["y_test_bin"]

    print("\nTraining Random Forest (binary)...")
    t0 = time.time()
    rf_bin = RandomForestClassifier(
        n_estimators=200, max_depth=None, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf_bin.fit(X_train, y_train_bin)
    rf_bin_time = time.time() - t0
    rf_bin_pred = rf_bin.predict(X_test)
    rf_bin_metrics = evaluate(
        y_test_bin, rf_bin_pred, labels=[0, 1],
        title="Random Forest — Binary (0=normal, 1=attack)",
        out_prefix="rf_binary",
    )
    joblib.dump(rf_bin, f"{MODELS_DIR}/rf_binary.joblib")
    fi = plot_feature_importance(rf_bin, feature_names, "rf_binary")
    summary["rf_binary"] = {"accuracy": rf_bin_metrics["accuracy"], "train_time_sec": rf_bin_time}

    print("\nTraining MLP neural net (binary)...")
    t0 = time.time()
    mlp_bin = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", max_iter=100,
        early_stopping=True, random_state=42,
    )
    mlp_bin.fit(X_train, y_train_bin)
    mlp_bin_time = time.time() - t0
    mlp_bin_pred = mlp_bin.predict(X_test)
    mlp_bin_metrics = evaluate(
        y_test_bin, mlp_bin_pred, labels=[0, 1],
        title="MLP Neural Net — Binary (0=normal, 1=attack)",
        out_prefix="mlp_binary",
    )
    joblib.dump(mlp_bin, f"{MODELS_DIR}/mlp_binary.joblib")
    summary["mlp_binary"] = {"accuracy": mlp_bin_metrics["accuracy"], "train_time_sec": mlp_bin_time}

    # ------------------------------------------------------------------
    # MULTI-CLASS CLASSIFICATION: normal / dos / probe / r2l / u2r
    # ------------------------------------------------------------------
    y_train_cat, y_test_cat = data["y_train_cat"], data["y_test_cat"]
    class_labels = ["normal", "dos", "probe", "r2l", "u2r"]

    print("\nTraining Random Forest (multi-class)...")
    t0 = time.time()
    rf_cat = RandomForestClassifier(
        n_estimators=200, max_depth=None, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf_cat.fit(X_train, y_train_cat)
    rf_cat_time = time.time() - t0
    rf_cat_pred = rf_cat.predict(X_test)
    rf_cat_metrics = evaluate(
        y_test_cat, rf_cat_pred, labels=class_labels,
        title="Random Forest — Multi-class",
        out_prefix="rf_multiclass",
    )
    joblib.dump(rf_cat, f"{MODELS_DIR}/rf_multiclass.joblib")
    summary["rf_multiclass"] = {"accuracy": rf_cat_metrics["accuracy"], "train_time_sec": rf_cat_time}

    print("\nTraining MLP neural net (multi-class)...")
    label_encoder = LabelEncoder()
    label_encoder.fit(class_labels)
    y_train_cat_enc = label_encoder.transform(y_train_cat)

    t0 = time.time()
    mlp_cat = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", max_iter=100,
        early_stopping=True, random_state=42,
    )
    mlp_cat.fit(X_train, y_train_cat_enc)
    mlp_cat_time = time.time() - t0
    mlp_cat_pred_enc = mlp_cat.predict(X_test)
    mlp_cat_pred = label_encoder.inverse_transform(mlp_cat_pred_enc)
    mlp_cat_metrics = evaluate(
        y_test_cat, mlp_cat_pred, labels=class_labels,
        title="MLP Neural Net — Multi-class",
        out_prefix="mlp_multiclass",
    )
    joblib.dump(mlp_cat, f"{MODELS_DIR}/mlp_multiclass.joblib")
    joblib.dump(label_encoder, f"{MODELS_DIR}/multiclass_label_encoder.joblib")
    summary["mlp_multiclass"] = {"accuracy": mlp_cat_metrics["accuracy"], "train_time_sec": mlp_cat_time}

    # Save feature names + scaler for the demo script
    joblib.dump(data["scaler"], f"{MODELS_DIR}/scaler.joblib")
    with open(f"{MODELS_DIR}/feature_names.json", "w") as fh:
        json.dump(feature_names, fh)

    with open(f"{OUTPUTS_DIR}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    save_environment_metadata(OUTPUTS_DIR)
    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    for name, m in summary.items():
        print(f"  {name:15s}  accuracy={m['accuracy']:.4f}  train_time={m['train_time_sec']:.1f}s")


if __name__ == "__main__":
    main()
