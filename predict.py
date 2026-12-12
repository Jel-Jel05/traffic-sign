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
VALID_CLASSES = {0, 1, 2, 3, 4, 5, 6}
MODEL_PATHS = (os.path.join(ROOT, "models", "model.joblib"),
               os.path.join(ROOT, "model.joblib"))

# Deterministic confidence-gated Test-Time Augmentation (TTA) defaults.
# Extra views run ONLY on uncertain images (max(p0) < TTA_CONF_THRESHOLD),
# keeping clean/confident images fast (~1.2-1.7x runtime) while boosting geometric
# and blur robustness on hard/corrupted signs.
TTA_CONF_THRESHOLD = 0.90
TTA_CONF_POWER = 3.0
TTA_ORIG_WEIGHT = 2.5
TTA_EXTRA_WEIGHTS = (1.0, 0.7, 0.8, 0.6, 0.6)  # crop10, crop18, unsharp, rot+12, rot-12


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


def _tta_extra_views(img):
    """Return 5 deterministic extra TTA views: crop10, crop18, unsharp, rot+12, rot-12."""
    import cv2

    h, w = img.shape[:2]

    def _crop(frac):
        dh = max(1, int(round(h * frac)))
        dw = max(1, int(round(w * frac)))
        if h - 2 * dh < 12 or w - 2 * dw < 12:
            return img
        return img[dh:h - dh, dw:w - dw].copy()

    def _rot(deg):
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(deg), 1.0)
        return cv2.warpAffine(
            img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    unsharp = cv2.addWeighted(img, 1.38, blur, -0.38, 0)
    return [_crop(0.10), _crop(0.18), unsharp, _rot(+12.0), _rot(-12.0)]


def _tta_features_one(folder, name, feature):
    """Extract feature vectors for all 5 deterministic extra TTA views of one image."""
    try:
        ensure_package()
        import cv2
        import pipeline as P

        img = cv2.imread(os.path.join(folder, name), cv2.IMREAD_COLOR)
        if img is None:
            return None
        views = _tta_extra_views(img)
        return [P.extract(v, feature) for v in views]
    except Exception:
        return None


def extract_tta_batch(folder, names, feature, parallel):
    """Extract extra TTA views for a subset of uncertain images in deterministic order."""
    if parallel and len(names) > 10:
        try:
            from joblib import Parallel, delayed
            return Parallel(n_jobs=-1, batch_size=4)(
                delayed(_tta_features_one)(folder, n, feature) for n in names
            )
        except Exception:
            pass
    return [_tta_features_one(folder, n, feature) for n in names]


def _predict_proba_safe(model, X):
    """Batch predict_proba with single-sample fallback."""
    import numpy as np

    try:
        return np.asarray(model.predict_proba(X), dtype=np.float64)
    except Exception as e:
        warn(f"batch predict_proba failed ({type(e).__name__}: {e}); predicting one by one")
        n_cls = len(getattr(model, "classes_", sorted(VALID_CLASSES)))
        out = np.zeros((len(X), n_cls), dtype=np.float64)
        for i, v in enumerate(X):
            try:
                out[i] = model.predict_proba(v[None, :])[0]
            except Exception:
                out[i, FALLBACK_CLASS] = 1.0
        return out


def fill_predictions(folder, names, preds, model_path=None, use_tta=True):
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

    X0 = np.stack(vectors)
    tta_enabled = bool(use_tta) and hasattr(model, "predict_proba")
    if tta_enabled:
        classes = np.asarray(getattr(model, "classes_", sorted(VALID_CLASSES)))
        p0 = _predict_proba_safe(model, X0)
        uncertain_idx = [i for i in range(len(ok_names)) if float(p0[i].max()) < TTA_CONF_THRESHOLD]
        probs = p0.copy()

        if uncertain_idx:
            unc_names = [ok_names[i] for i in uncertain_idx]
            extra_vecs = extract_tta_batch(folder, unc_names, feature, parallel)

            flat_vecs = []
            owner_meta = []  # (idx_in_probs, view_weight)
            for idx_p, vlist in zip(uncertain_idx, extra_vecs):
                if vlist is None or len(vlist) != len(TTA_EXTRA_WEIGHTS):
                    continue
                for v, w in zip(vlist, TTA_EXTRA_WEIGHTS):
                    if v is not None:
                        flat_vecs.append(v)
                        owner_meta.append((idx_p, float(w)))

            if flat_vecs:
                p_extra = _predict_proba_safe(model, np.stack(flat_vecs))
                accum = {}
                denom = {}
                for idx_p in uncertain_idx:
                    cw0 = float(TTA_ORIG_WEIGHT) * (float(p0[idx_p].max()) ** TTA_CONF_POWER)
                    accum[idx_p] = cw0 * p0[idx_p]
                    denom[idx_p] = cw0
                for (idx_p, w), pv in zip(owner_meta, p_extra):
                    cw = w * (float(pv.max()) ** TTA_CONF_POWER)
                    accum[idx_p] += cw * pv
                    denom[idx_p] += cw
                for idx_p in uncertain_idx:
                    if denom[idx_p] > 1e-12:
                        probs[idx_p] = accum[idx_p] / denom[idx_p]

        labels = classes[np.argmax(probs, axis=1)]
    else:
        try:
            labels = model.predict(X0)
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
    ap.add_argument("--no-tta", action="store_true",
                    help="disable confidence-gated deterministic TTA (for local ablations)")
    args = ap.parse_args()

    try:
        names = list_pngs(args.input_dir)
    except OSError as e:
        warn(f"cannot list {args.input_dir}: {e}")
        names = []

    preds = {n: FALLBACK_CLASS for n in names}
    try:
        fill_predictions(args.input_dir, names, preds, args.model, use_tta=not args.no_tta)
    except Exception as e:
        warn(f"model pipeline unavailable ({type(e).__name__}: {e}); "
             f"every image gets fallback class {FALLBACK_CLASS}")
    write_csv(args.output_csv, names, preds)
    print(f"wrote {len(names)} predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
