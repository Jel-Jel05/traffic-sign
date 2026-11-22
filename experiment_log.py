"""Append one markdown table row per CV run to EXPERIMENTS.md (feeds the report)."""
import datetime
import os
import re
import subprocess

import numpy as np
from sklearn.metrics import f1_score, recall_score

from common import CLASS_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "reports", "EXPERIMENTS.md")
COLS = ["#", "date", "commit", "feature", "model", "PCA", "model params",
        "mean F1 ± std", "pooled F1", "F1 per class 0-4", "Speed-20 recall", "note"]
HEADER = "| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS) + "\n"


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "n/a"


def _params(clf):
    """Only the settings that differ from sklearn's defaults (random_state/n_jobs hidden)."""
    default = type(clf)().get_params()
    return ", ".join(f"{k}={v}" for k, v in sorted(clf.get_params().items())
                     if k not in ("random_state", "n_jobs") and v != default.get(k))


def log_experiment(feature, model_name, model, pca, fold_scores, y, oof, note=""):
    """model = the sklearn Pipeline (its 'clf' step is read for parameters)."""
    labels = sorted(CLASS_NAMES)
    per_class = f1_score(y, oof, labels=labels, average=None, zero_division=0)
    pooled = f1_score(y, oof, labels=labels, average="weighted", zero_division=0)
    rec20 = recall_score(y, oof, labels=[0], average=None, zero_division=0)[0]

    text = open(LOG, encoding="utf-8").read() if os.path.isfile(LOG) else ""
    prefix = ""
    if "| # |" not in text:                       # first run: add the table header
        prefix = ("" if text.endswith("\n") or not text else "\n") + "\n" + HEADER
    n = len(re.findall(r"^\|\s*\d+\s*\|", text, flags=re.M)) + 1

    row = [str(n), datetime.date.today().isoformat(), _commit(), feature, model_name,
           str(pca) if pca else "-", _params(model.named_steps["clf"]) or "defaults",
           f"{np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}", f"{pooled:.4f}",
           " / ".join(f"{v:.2f}" for v in per_class), f"{rec20:.2f}",
           note.replace("|", "/")]
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(prefix + "| " + " | ".join(row) + " |\n")
    print(f"logged experiment #{n} -> EXPERIMENTS.md")