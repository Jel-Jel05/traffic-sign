"""Glues the modules together. Used by BOTH train.py and predict.py so they can never diverge.
Owner: Member D. Only add/remove feature blocks here after the val F1 says it helps.
"""
import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from feature_extraction.canonical_features import (
    canonical_only,
    cropped_hog_hist_canonical,
    hog_hist_canonical,
    hog_hist_masked,
    masked_hog_hist_canonical,
)
from feature_extraction.config import DEFAULT_CONFIG
from feature_extraction.feature_set import FeatureSet
from preprocessing.preprocess import preprocess

from common import IMG_SIZE, SEED
from preprocessing.preprocess_pipeline import preprocess_pipeline

#  ------------ features ------------
def dummy_features(bgr):
    """Dummy baseline: 32x32 raw pixels (3072) + HSV colour histogram (48). No segmentation."""
    raw = cv2.resize(bgr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    hsv = cv2.cvtColor(cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2HSV)
    hist = []
    for ch, top in enumerate((180, 256, 256)):          # OpenCV hue is 0..179
        h, _ = np.histogram(hsv[..., ch], bins=16, range=(0, top))
        hist.append(h / max(h.sum(), 1))                 # L1-normalise: size independent
    return np.concatenate([raw, *hist]).astype(np.float32)


_FS = None
def _feature_set():
    """FeatureSet is built once and reused (it measures group sizes on construction)."""
    global _FS
    if _FS is None:
        _FS = FeatureSet(DEFAULT_CONFIG)   
    return _FS

def hog_hist(bgr):
    """current best: preprocess E030 (resize -> CLAHE -> bilateral), then FeatureSet."""
    img = preprocess(preprocess(bgr, method="clahe"), method="bilateral")
    return _feature_set().extract_features(img)

def hog_hist_clean(bgr):
    return _feature_set().extract_features(preprocess_pipeline(bgr))

FEATURES = {
    "dummy": dummy_features,
    "hog_hist": hog_hist,
    "hog_hist_clean": hog_hist_clean,
    "hog_hist_masked": hog_hist_masked,
    "canonical_only": canonical_only,
    "hog_hist_canonical": hog_hist_canonical,
    "cropped_hog_hist_canonical": cropped_hog_hist_canonical,
    "masked_hog_hist_canonical": masked_hog_hist_canonical,
}
SLOW_FEATURES = {
    "hog_hist_clean",
    "hog_hist_masked",
    "canonical_only",
    "hog_hist_canonical",
    "cropped_hog_hist_canonical",
    "masked_hog_hist_canonical",
}
DEFAULT_FEATURE = "hog_hist_clean"


def extract(bgr, feature=DEFAULT_FEATURE):
    """One BGR image -> 1D float32 vector. May raise; callers decide the fallback."""
    return FEATURES[feature](bgr)


# ------------ model ------------
def build_model(kind="svm", pca=None):
    """scaler -> (optional PCA) -> classifier, as ONE sklearn Pipeline.
    pca: None, or a float in (0,1) = fraction of variance to keep.
    Fitting everything inside the Pipeline means CV never leaks validation statistics
    into the scaler/PCA.
    """
    clfs = {
        "svm": lambda: SVC(kernel="rbf", C=10, gamma="scale",
                           class_weight="balanced", random_state=SEED),
        "rf": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                             n_jobs=-1, random_state=SEED),
        "knn": lambda: KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "hgb": lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
        "lr": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
        "linsvc": lambda: LinearSVC(C=0.01, class_weight="balanced", random_state=SEED,
                                    dual="auto", max_iter=10000),
    }
    if kind not in clfs:
        raise ValueError(f"unknown model {kind!r}; choose from {list(clfs)}")
    steps = [("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=pca, svd_solver="full", random_state=SEED)))
    steps.append(("clf", clfs[kind]()))
    return Pipeline(steps)
