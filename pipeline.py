"""Glues the modules together. Used by BOTH train.py and predict.py so they can never diverge.
Owner: Member D. Only add/remove feature blocks here after the val F1 says it helps.
"""
import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from feature_extraction.canonical_features import (
    HOG_COLOR_CANONICAL_GROUPS,
    canonical_only,
    cropped_hog_hist_canonical,
    hog_color_canonical,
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
    "hog_color_canonical": hog_color_canonical,
    "cropped_hog_hist_canonical": cropped_hog_hist_canonical,
    "masked_hog_hist_canonical": masked_hog_hist_canonical,
}
SLOW_FEATURES = {
    "hog_hist_clean",
    "hog_hist_masked",
    "canonical_only",
    "hog_hist_canonical",
    "hog_color_canonical",
    "cropped_hog_hist_canonical",
    "masked_hog_hist_canonical",
}
DEFAULT_FEATURE = "hog_hist_clean"

# Default per-group weights for block-balanced scaling.
DEFAULT_BLOCK_WEIGHTS = {
    "color": 0.35,
    "hist": 0.35,
    "hog": 1.0,
    "inner_hog": 0.73,
    "digit": 0.0,
}
FEATURE_GROUPS = {
    "hog_color_canonical": HOG_COLOR_CANONICAL_GROUPS,
}


def extract(bgr, feature=DEFAULT_FEATURE):
    """One BGR image -> 1D float32 vector. May raise; callers decide the fallback."""
    return FEATURES[feature](bgr)


class BlockNormalizer(BaseEstimator, TransformerMixin):
    """Feature-group normalizer preventing high-dim HOG dominance and tiny-std z-score blowups.

    Modes:
      - "block_l2": L2-normalize each feature group per sample, then multiply by its weight.
      - "safe_std": StandardScaler with variance floor `min_scale` and z-score clipping `[-clip, clip]`.
      - "block_safe_std": safe_std per feature, then rescale each block by w * sqrt(max_dim / dim)
        so every group gets balanced L2 budget while keeping features O(1) for L-BFGS convergence.
    """

    def __init__(self, mode="block_safe_std", groups=None, weights=None, min_scale=0.05, clip=8.0):
        self.mode = mode
        self.groups = groups
        self.weights = weights
        self.min_scale = min_scale
        self.clip = clip

    def _resolved_groups(self, n_features):
        if self.groups:
            return list(self.groups.items())
        return [("all", slice(0, n_features))]

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        self.n_features_in_ = X.shape[1]
        if self.mode in ("safe_std", "block_safe_std"):
            n, d = X.shape
            s1 = np.zeros(d, dtype=np.float64)
            s2 = np.zeros(d, dtype=np.float64)
            for i in range(0, n, 2048):
                chunk = X[i:i + 2048].astype(np.float64)
                s1 += chunk.sum(axis=0)
                s2 += (chunk * chunk).sum(axis=0)
            mean = s1 / max(n, 1)
            var = np.maximum(s2 / max(n, 1) - mean * mean, 0.0)
            self.mean_ = mean.astype(np.float32)
            # Floor std so near-constant masked corner cells never blow up on OOD inputs.
            self.scale_ = np.maximum(np.sqrt(var), float(self.min_scale)).astype(np.float32)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.mode in ("safe_std", "block_safe_std"):
            Z = X - self.mean_
            Z /= self.scale_
            if self.clip is not None:
                c = float(self.clip)
                np.clip(Z, -c, c, out=Z)
            if self.mode == "safe_std":
                return Z
            weights = self.weights or {}
            resolved = self._resolved_groups(Z.shape[1])
            max_dim = max(sl.stop - sl.start for _, sl in resolved)
            for name, sl in resolved:
                dim = sl.stop - sl.start
                w = float(weights.get(name, 1.0))
                Z[:, sl] *= np.float32(w * np.sqrt(max_dim / max(dim, 1)))
            return Z

        if self.mode == "block_l2":
            out = np.empty_like(X, dtype=np.float32)
            weights = self.weights or {}
            for name, sl in self._resolved_groups(X.shape[1]):
                w = np.float32(weights.get(name, 1.0))
                block = X[:, sl]
                norms = np.linalg.norm(block, axis=1, keepdims=True)
                out[:, sl] = np.where(norms > 1e-8, block / np.maximum(norms, np.float32(1e-8)) * w, np.float32(0.0))
            return out

        raise ValueError(f"unknown BlockNormalizer mode {self.mode!r}")


class LRSVMEnsemble(BaseEstimator, ClassifierMixin):
    """Soft-voting ensemble blending full-dim L2 LogisticRegression with PCA + calibrated RBF-SVM.
    Both branches consume the shared outer scaler output so scaling runs only once.
    """

    def __init__(self, lr_C=0.0001, pca_components=400, svm_C=10.0,
                 lr_weight=0.6, svm_weight=0.4, random_state=SEED):
        self.lr_C = lr_C
        self.pca_components = pca_components
        self.svm_C = svm_C
        self.lr_weight = lr_weight
        self.svm_weight = svm_weight
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.lr_ = LogisticRegression(
            C=self.lr_C, max_iter=2000, class_weight="balanced"
        ).fit(X, y)
        self.classes_ = self.lr_.classes_
        self.pca_ = PCA(
            n_components=self.pca_components, svd_solver="randomized",
            random_state=self.random_state,
        ).fit(X)
        Xp = self.pca_.transform(X).astype(np.float32)
        self.svm_ = CalibratedClassifierCV(
            SVC(kernel="rbf", C=self.svm_C, gamma="scale",
                class_weight="balanced", random_state=self.random_state),
            cv=3, method="sigmoid", ensemble=False,
        ).fit(Xp, y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        p_lr = self.lr_.predict_proba(X)
        p_svm = self.svm_.predict_proba(self.pca_.transform(X).astype(np.float32))
        total = float(self.lr_weight) + float(self.svm_weight)
        return (float(self.lr_weight) * p_lr + float(self.svm_weight) * p_svm) / total

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ------------ model ------------
def build_model(kind="svm", pca=None, scaler="standard", feature=None):
    """scaler -> (optional PCA) -> classifier, as ONE sklearn Pipeline.
    pca: None, float in (0,1) = variance fraction, or int >= 1 = fixed components.
    scaler: "standard" (default), "safe_std", "block_l2", or "block_safe_std".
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
        "lda": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "lr_svm": lambda: LRSVMEnsemble(random_state=SEED),
    }
    if kind not in clfs:
        raise ValueError(f"unknown model {kind!r}; choose from {list(clfs)}")
    if scaler == "standard":
        scale_step = StandardScaler()
    elif scaler in ("safe_std", "block_l2", "block_safe_std"):
        groups = FEATURE_GROUPS.get(feature)
        scale_step = BlockNormalizer(mode=scaler, groups=groups, weights=dict(DEFAULT_BLOCK_WEIGHTS))
    else:
        raise ValueError(f"unknown scaler {scaler!r}")
    steps = [("scale", scale_step)]
    if pca:
        if pca >= 1:
            steps.append(("pca", PCA(n_components=int(pca), svd_solver="randomized", random_state=SEED)))
        else:
            steps.append(("pca", PCA(n_components=pca, svd_solver="full", random_state=SEED)))
    steps.append(("clf", clfs[kind]()))
    return Pipeline(steps)
