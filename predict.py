"""Autograder entry point:  python predict.py --input-dir DIR --output-csv predictions.csv
Rules: only .png files, header file_name,class, one row per png, never crash.
"""

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FALLBACK_CLASS = 1
VALID_CLASSES = {0, 1, 2, 3, 4}
MODEL_PATHS = (os.path.join(ROOT, "models", "model.joblib"),
               os.path.join(ROOT, "model.joblib"))


def warn(msg):
    print(f"WARNING: {msg}", file=sys.stderr)


def list_pngs(folder):
    """Only files whose name ends in .png, sorted so the output order is deterministic."""
    return sorted(f for f in os.listdir(folder)
                  if f.endswith(".png") and os.path.isfile(os.path.join(folder, f)))

def ensure_package():
    """The team's modules import each other as `traffic_sign.<module>`. If the repo is not
    importable under that name (the autograder clones into an unknown folder), register
    this folder under that name. Does nothing when `traffic_sign` already imports."""
    try:
        import traffic_sign
        return
    except ImportError:
        pass
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "traffic_sign", os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["traffic_sign"] = pkg
    spec.loader.exec_module(pkg)


def load_model(model_path=None):
    import joblib
    import sklearn
    for path in ([model_path] if model_path else MODEL_PATHS):
        if os.path.isfile(path):
            bundle = joblib.load(path)
            if bundle.get("sklearn") != sklearn.__version__:
                warn(f"model trained with scikit-learn {bundle.get('sklearn')}, "
                     f"running {sklearn.__version__}")
            return bundle
    raise FileNotFoundError(f"model not found: {model_path or 'models/ or the repo root'}")

def _features_one(folder, name, feature):
    """Feature vector for one image, or None if it fails (the image keeps the fallback class).
    Module-level and self-contained so joblib worker processes can run it: each worker is a
    fresh Python, so it must register `traffic_sign` and import cv2/pipeline itself."""
    try:
        ensure_package()
        import cv2
        import pipeline as P
        img = cv2.imread(os.path.join(folder, name), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("unreadable image")
        return P.extract(img, feature)
    except Exception as e:
        warn(f"{name}: {type(e).__name__}: {e} -> fallback class {FALLBACK_CLASS}")
        return None


def extract_all(folder, names, feature, parallel):
    """Features for every image. With parallel=True it uses all CPU cores and falls back
    to one core if that fails. joblib keeps the input order, so the output is identical."""
    if parallel:
        try:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=-1, batch_size=8)(
                delayed(_features_one)(folder, n, feature) for n in names)
            if names and all(v is None for v in results):
                raise RuntimeError("every image failed in the worker processes")
            return results
        except Exception as e:                   # never crash: fall back to one core
            warn(f"parallel feature extraction failed ({type(e).__name__}: {e}); using one core")
    return [_features_one(folder, n, feature) for n in names]


def fill_predictions(folder, names, preds, model_path=None):
    """Predict every readable image; unreadable ones keep the fallback class."""
    ensure_package()
    import numpy as np
    import pipeline as P

    bundle = load_model(model_path)
    model, feature = bundle["model"], bundle["feature"]

    # Worker processes take ~40 s to start, so only use them for slow features.
    parallel = feature in getattr(P, "SLOW_FEATURES", ()) and len(names) > 50
    results = extract_all(folder, names, feature, parallel)

    ok_names = [n for n, v in zip(names, results) if v is not None]
    vectors = [v for v in results if v is not None]
    if not vectors:
        return

    try:
        labels = model.predict(np.stack(vectors))
    except Exception as e:                          # fall back to one image at a time
        warn(f"batch predict failed ({type(e).__name__}: {e}); predicting one by one")
        labels = []
        for v in vectors:
            try:
                labels.append(model.predict(v[None, :])[0])
            except Exception:
                labels.append(FALLBACK_CLASS)
    for name, label in zip(ok_names, labels):
        label = int(label)
        preds[name] = label if label in VALID_CLASSES else FALLBACK_CLASS


def write_csv(path, names, preds):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file_name", "class"])
        for name in names:
            writer.writerow([name, preds[name]])


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--model", default=None,
                    help="model .joblib to use (default: models/model.joblib); for local tests only")
    args = ap.parse_args()

    try:
        names = list_pngs(args.input_dir)
    except OSError as e:
        warn(f"cannot list {args.input_dir}: {e}")
        names = []

    preds = {n: FALLBACK_CLASS for n in names}
    try:
        fill_predictions(args.input_dir, names, preds, args.model)
    except Exception as e:
        warn(f"model pipeline unavailable ({type(e).__name__}: {e}); "
             f"every image gets fallback class {FALLBACK_CLASS}")
    write_csv(args.output_csv, names, preds)
    print(f"wrote {len(names)} predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
