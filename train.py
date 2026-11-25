"""OWNER: Member D (Model and delivery).
Usage:
  python train.py --data DIR                # fit on folds.json train, report on val
  python train.py --data DIR --final        # fit on ALL data, save model.joblib (commit it!)
  python train.py --data DIR --augment 2    # add 2 augmented copies per train image
"""

import argparse
import json
import os
import ast

import joblib
import numpy as np
import sklearn
from sklearn.metrics import f1_score

from experiment_log import log_experiment
import pipeline as P
from common import CLASS_NAMES, load_image, load_labeled_dataset
from evaluate import report
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))


def get_features(names, paths, feature, refresh):
    """Feature extraction is the slow part, so cache it in .cache/<feature>.npz.
    The cache is used only if the file-name list is identical."""
    tag = hashlib.md5("|".join(names).encode()).hexdigest()[:8]
    cache = os.path.join(HERE, ".cache", f"{feature}_{tag}.npz")
    if not refresh and os.path.isfile(cache):
        z = np.load(cache)
        if z["names"].tolist() == list(names):
            return z["X"]
    X = []
    for i, p in enumerate(paths):
        img = load_image(p)
        if img is None:
            raise IOError(f"unreadable training image: {p}")
        X.append(P.extract(img, feature))
        if (i + 1) % 500 == 0:
            print(f"  features {i + 1}/{len(paths)}")
    X = np.stack(X)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, names=np.array(names))
    return X


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feature", default=P.DEFAULT_FEATURE, choices=list(P.FEATURES))
    ap.add_argument("--model", default="svm",
                    choices=["linsvc", "svm", "rf", "knn", "hgb", "lr"])
    ap.add_argument("--pca", type=float, default=None, help="variance to keep, e.g. 0.95")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="ignore the feature cache")
    ap.add_argument("--note", default="", help="free text saved in EXPERIMENTS.md")
    ap.add_argument("--no-log", action="store_true", help="do not write EXPERIMENTS.md")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                help="override a classifier parameter, e.g. --set C=5 (repeatable)")
    ap.add_argument("--out", default=None,
                help="where --final saves the model (default: models/model.joblib)")
    args = ap.parse_args()

    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            v = ast.literal_eval(v)          # 5 -> int, 0.1 -> float, 'l2' -> str
        except (ValueError, SyntaxError):
            pass
        overrides["clf__" + k] = v

    def make_model():
        """Fresh pipeline with the command-line overrides applied."""
        return P.build_model(args.model, args.pca).set_params(**overrides)

    names, paths, y = load_labeled_dataset(args.data)
    X = get_features(names, paths, args.feature, args.refresh)
    print(f"X = {X.shape}, model={args.model}, pca={args.pca}, feature={args.feature}")

    if not args.final:
        fold_of = json.load(open(os.path.join(HERE, "folds.json")))["fold_of"]
        try:
            fold = np.array([fold_of[n] for n in names])
        except KeyError as e:
            raise SystemExit(f"{e} not in folds.json - re-run make_folds.py")
        oof = np.empty_like(y)                    # out-of-fold prediction for every image
        scores = []
        for k in sorted(set(fold)):
            tr, va = fold != k, fold == k
            m = make_model().fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])
            scores.append(f1_score(y[va], oof[va], average="weighted"))
            print(f"  fold {k}: weighted F1 = {scores[-1]:.4f}")
        print(f"mean {np.mean(scores):.4f} +- {np.std(scores):.4f}")
        report(y, oof, f"{args.model} pca={args.pca} {args.feature} (out-of-fold)")
        if not args.no_log:
          log_experiment(args.feature, args.model,
                         make_model(), args.pca,
                         scores, y, oof, args.note)
    else:
        model = make_model().fit(X, y)
        out = args.out or os.path.join(HERE, "models", "model.joblib")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        joblib.dump({"model": model, "feature": args.feature,
                     "sklearn": sklearn.__version__, "classes": sorted(CLASS_NAMES)},
                    out, compress=3)
        print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
  