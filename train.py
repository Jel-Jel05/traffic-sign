"""OWNER: Member D (Model and delivery).
Usage:
  python train.py --data DIR                # fit on folds.json train, report on val
  python train.py --data DIR --final        # fit on ALL data, save model.joblib (commit it!)
  python train.py --data DIR --final --out .cache/holdout_model.joblib   # save elsewhere
  python train.py --data DIR --augment 3    # add 3 augmented copies per class-0 train image
  python train.py --data DIR --augment 3 --augment-classes 0,1   # augment classes 0 and 1
"""

import argparse
import ast
import hashlib
import json
import os
import zlib
from joblib import Parallel, delayed

import joblib
import numpy as np
import sklearn
from sklearn.metrics import f1_score

from experiment_log import log_experiment
import augment as A
import pipeline as P
from common import CLASS_NAMES, SEED, load_image, load_labeled_dataset
from evaluate import report

HERE = os.path.dirname(os.path.abspath(__file__))

def _extract_path(path, feature):
    """Load one image and return its feature vector (run in a worker process)."""
    img = load_image(path)
    if img is None:
        raise IOError(f"unreadable training image: {path}")
    return P.extract(img, feature)

def get_features(names, paths, feature, refresh):
    """Feature extraction is the slow part, so cache it in .cache/<feature>_<hash>.npz.
    The hash comes from the file-name list, so each data folder (data/, data_holdout/train)
    gets its own cache file and they do not overwrite each other."""
    tag = hashlib.md5("|".join(names).encode()).hexdigest()[:8]
    cache = os.path.join(HERE, ".cache", f"{feature}_{tag}.npz")
    if not refresh and os.path.isfile(cache):
        z = np.load(cache)
        if z["names"].tolist() == list(names):
            return z["X"]
        
    X = Parallel(n_jobs=-1, verbose=10, batch_size=8)(
    delayed(_extract_path)(p, feature) for p in paths)
    X = np.stack(X)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, names=np.array(names))
    return X


def get_aug_features(names, paths, y, feature, copies, classes, refresh):
    """Features of `copies` augmented versions of every image whose class is in `classes`.
    Returns (X_aug, y_aug, src). src[i] is the index of the original image, so CV can keep
    copies of validation images out of training.
    Deterministic: each copy's generator is seeded from SEED, the copy number and the file
    name. Cached; the cache name includes a hash of augment.py, so editing it rebuilds."""
    pick = [i for i in range(len(names)) if int(y[i]) in classes]
    if not pick:
        raise SystemExit(f"no images of classes {sorted(classes)} to augment")
    with open(A.__file__, "rb") as f:
        aug_hash = hashlib.md5(f.read()).hexdigest()[:8]
    key = "|".join(names[i] for i in pick) + f"|copies={copies}|seed={SEED}|aug={aug_hash}"
    tag = hashlib.md5(key.encode()).hexdigest()[:8]
    cache = os.path.join(HERE, ".cache", f"{feature}_aug_{tag}.npz")
    if not refresh and os.path.isfile(cache):
        z = np.load(cache)
        return z["X"], z["y"], z["src"]

    X, src = [], []
    for n, i in enumerate(pick):
        img = load_image(paths[i])
        if img is None:
            raise IOError(f"unreadable training image: {paths[i]}")
        for j in range(copies):
            rng = np.random.default_rng([SEED, j, zlib.crc32(names[i].encode())])
            X.append(P.extract(A.augment(img, rng), feature))
            src.append(i)
        if (n + 1) % 100 == 0:
            print(f"  augmented {n + 1}/{len(pick)} images")
    X, src = np.stack(X), np.array(src, dtype=int)
    ya = y[src]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, y=ya, src=src)
    return X, ya, src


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
    ap.add_argument("--augment", type=int, default=0, metavar="N",
                    help="add N augmented copies of each training image of --augment-classes")
    ap.add_argument("--augment-classes", default="0",
                    help="comma-separated classes to augment (default: 0 = Speed Limit 20)")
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

    aug_classes = sorted({int(c) for c in args.augment_classes.split(",") if c.strip()})
    if args.augment > 0:
        Xa, ya, src = get_aug_features(names, paths, y, args.feature, args.augment,
                                       set(aug_classes), args.refresh)
        print(f"augmented: +{len(ya)} images ({args.augment} per image of class {aug_classes})")
    else:
        Xa, ya, src = X[:0], y[:0], np.empty(0, dtype=int)
    note = args.note
    if args.augment > 0:
        note = f"{note} [augment {args.augment}x class {aug_classes}]".strip()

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
            tra = tr[src]                         # copies whose ORIGINAL is a training image
            m = make_model().fit(np.vstack([X[tr], Xa[tra]]),
                                 np.concatenate([y[tr], ya[tra]]))
            oof[va] = m.predict(X[va])            # validate on real images only
            scores.append(f1_score(y[va], oof[va], average="weighted"))
            print(f"  fold {k}: weighted F1 = {scores[-1]:.4f}")
        print(f"mean {np.mean(scores):.4f} +- {np.std(scores):.4f}")
        report(y, oof, f"{args.model} pca={args.pca} {args.feature} (out-of-fold)")
        if not args.no_log:
            log_experiment(args.feature, args.model,
                           make_model(), args.pca,
                           scores, y, oof, note)
    else:
        model = make_model().fit(np.vstack([X, Xa]), np.concatenate([y, ya]))
        out = args.out or os.path.join(HERE, "models", "model.joblib")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        joblib.dump({"model": model, "feature": args.feature,
                     "sklearn": sklearn.__version__, "classes": sorted(CLASS_NAMES),
                     "augment": {"copies": args.augment, "classes": aug_classes}},
                    out, compress=3)
        print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
