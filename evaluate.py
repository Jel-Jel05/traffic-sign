"""Shared evaluation. Everyone reports numbers from here so results are comparable.
Library use:  from evaluate import report
CLI use:      python evaluate.py --pred predictions.csv --labels labels.csv
"""
import argparse
import csv

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from traffic_sign.common import CLASS_NAMES

from common import CLASS_NAMES

def report(y_true, y_pred, title=""):
    """Print weighted F1, the confusion matrix and a per-class report. Returns the F1."""
    labels = sorted(CLASS_NAMES)  # [0, 1, 2, 3, 4], fixed order for every report

    # The main score we are ranked on.
    f1 = f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    print(f"=== {title} weighted F1 = {f1:.4f} ===")

    # Rows = true class, columns = predicted class.
    # Numbers off the diagonal are mistakes, e.g. row 0, column 1 = Speed 20 called Speed 30.
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=labels))

    # Precision, recall and F1 for each class separately.
    print(classification_report(
        y_true, y_pred, labels=labels,
        target_names=[CLASS_NAMES[i] for i in labels], zero_division=0,
    ))
    return f1


def _read_csv(path):
    """Read a file_name,class CSV into a dict {file_name: class}."""
    with open(path, newline="") as f:
        return {row["file_name"]: int(row["class"]) for row in csv.DictReader(f)}


if __name__ == "__main__":
    # Lets you score a predictions CSV against a ground-truth CSV from the terminal.
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="CSV produced by predict.py")
    ap.add_argument("--labels", required=True, help="CSV with the true classes")
    args = ap.parse_args()

    preds, truth = _read_csv(args.pred), _read_csv(args.labels)
    names = sorted(truth)
    # A missing prediction becomes -1, which counts as wrong.
    report(
        np.array([truth[n] for n in names]),
        np.array([preds.get(n, -1) for n in names]),
        "CSV",
    )