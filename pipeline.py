"""Glues the modules together. Used by BOTH train.py and predict.py so they can never diverge.
Owner: Member D. Only add/remove feature blocks here after the val F1 says it helps.
"""
import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from threadpoolctl import threadpool_limits
from feature_extraction.canonical_features import (
    canonical_only,
    clean_hog_hist_canonical,
    clean_plus_all3,
    clean_plus_digit_hog,
    clean_plus_gabor,
    clean_plus_lbp,
    cropped_hog_hist_canonical,
    get_feature_blocks,
    hog_hist_canonical,
    hog_hist_masked,
    masked_hog_hist_canonical,
    inner_hog_hist_canonical,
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
    "inner_hog_hist_canonical": inner_hog_hist_canonical,
    "hog_hist_canonical": hog_hist_canonical,
    "cropped_hog_hist_canonical": cropped_hog_hist_canonical,
    "masked_hog_hist_canonical": masked_hog_hist_canonical,
    "clean_hog_hist_canonical": clean_hog_hist_canonical,
    "clean_plus_digit_hog": clean_plus_digit_hog,
    "clean_plus_lbp": clean_plus_lbp,
    "clean_plus_gabor": clean_plus_gabor,
    "clean_plus_all3": clean_plus_all3,
}
SLOW_FEATURES = {
    "hog_hist_clean",
    "hog_hist_masked",
    "canonical_only",
    "inner_hog_hist_canonical",
    "hog_hist_canonical",
    "cropped_hog_hist_canonical",
    "masked_hog_hist_canonical",
    "clean_hog_hist_canonical",
    "clean_plus_digit_hog",
    "clean_plus_lbp",
    "clean_plus_gabor",
    "clean_plus_all3",
}
DEFAULT_FEATURE = "clean_plus_digit_hog"


def extract(bgr, feature=DEFAULT_FEATURE):
    """One BGR image -> 1D float32 vector. May raise; callers decide the fallback."""
    return FEATURES[feature](bgr)


# ------------ model ------------
class BlockWeighter(BaseEstimator, TransformerMixin):
    """Equalize and/or reweight feature blocks by their column slices."""

    def __init__(self, blocks=None, equalize=False, weights=None):
        self.blocks = blocks
        self.equalize = equalize
        self.weights = weights

    def _validate_weights(self):
        if self.weights is not None:
            if self.blocks is None:
                raise ValueError("weights requires blocks to be set")
            if len(self.weights) != len(self.blocks):
                raise ValueError(
                    f"Expected {len(self.blocks)} weights, got {len(self.weights)}"
                )

    def fit(self, X, y=None):
        self._validate_weights()
        return self

    def transform(self, X):
        out = np.array(X, copy=True, dtype=np.float64)
        if self.blocks is None:
            return out
        self._validate_weights()
        for i, (_name, sl) in enumerate(self.blocks):
            dims = sl.stop - sl.start
            if self.equalize and dims > 0:
                out[:, sl] /= np.sqrt(float(dims))
            if self.weights is not None:
                out[:, sl] *= float(self.weights[i])
        return out


class SoftVoteClassifier(ClassifierMixin, BaseEstimator):
    """Soft-voting ensemble of LogisticRegression and block-PCA HistGradientBoosting."""

    def __init__(
        self,
        blocks=None,
        C=0.1,
        pca_components=60,
        pca_min_dims=1000,
        max_iter=2000,
        random_state=SEED,
    ):
        self.blocks = blocks
        self.C = C
        self.pca_components = pca_components
        self.pca_min_dims = pca_min_dims
        self.max_iter = max_iter
        self.random_state = random_state

    def _build_hgb(self, n_samples, n_features):
        hgb = HistGradientBoostingClassifier(
            class_weight="balanced",
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=31,
            max_features=0.2,
            random_state=self.random_state,
        )
        if self.blocks:
            transformers = []
            for name, sl in self.blocks:
                dims = sl.stop - sl.start
                if dims >= self.pca_min_dims:
                    n_comp = min(int(self.pca_components), dims, n_samples)
                    proj = PCA(n_components=n_comp, random_state=self.random_state)
                else:
                    proj = "passthrough"
                transformers.append((name, proj, sl))
            ct = ColumnTransformer(transformers=transformers, remainder="drop")
            return Pipeline([("proj", ct), ("hgb", hgb)])

        if n_features >= self.pca_min_dims:
            n_comp = min(int(self.pca_components), n_features, n_samples)
            return Pipeline([
                ("pca", PCA(n_components=n_comp, random_state=self.random_state)),
                ("hgb", hgb),
            ])
        return hgb

    def fit(self, X, y):
        lr = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        hgb = self._build_hgb(X.shape[0], X.shape[1])
        self.estimator_ = VotingClassifier(
            estimators=[("lr", lr), ("hgb", hgb)],
            voting="soft",
        )
        with threadpool_limits(limits=1, user_api="openmp"):
            self.estimator_.fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class HierarchicalClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage classifier: coarse SoftVote, then fine specialist on ``merge_classes``."""

    def __init__(
        self,
        blocks=None,
        stage2_blocks=("inner_hog", "digit", "left_digit_hog"),
        merge_classes=(0, 1),
        C=0.1,
        stage2_equalize=True,
        stage2_weights=None,
        stage2_C=1.0,
        max_iter=2000,
        random_state=SEED,
    ):
        self.blocks = blocks
        self.stage2_blocks = stage2_blocks
        self.merge_classes = merge_classes
        self.C = C
        self.stage2_equalize = stage2_equalize
        self.stage2_weights = stage2_weights
        self.stage2_C = stage2_C
        self.max_iter = max_iter
        self.random_state = random_state

    def _select_stage2(self, X):
        if not self.stage2_slices_:
            return X
        return np.hstack([X[:, sl] for sl in self.stage2_slices_])

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.sort(np.unique(y))
        merged_set = set(self.merge_classes)
        self.merged_present_ = [c for c in self.classes_ if c in merged_set]
        self.other_classes_ = [c for c in self.classes_ if c not in merged_set]

        if len(self.merged_present_) < 2:
            self.stage1_ = SoftVoteClassifier(
                blocks=self.blocks,
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.random_state,
            ).fit(X, y)
            self.stage2_ = None
            self.stage2_slices_ = []
            return self

        self.other_to_coarse_ = {
            c: idx + 1 for idx, c in enumerate(self.other_classes_)
        }
        y_coarse = np.array(
            [0 if c in merged_set else self.other_to_coarse_[c] for c in y],
            dtype=int,
        )
        self.stage1_ = SoftVoteClassifier(
            blocks=self.blocks,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(X, y_coarse)

        rel_blocks = []
        if self.blocks:
            self.stage2_slices_ = []
            offset = 0
            for name, sl in self.blocks:
                if name in self.stage2_blocks:
                    self.stage2_slices_.append(sl)
                    dims = sl.stop - sl.start
                    rel_blocks.append((name, slice(offset, offset + dims)))
                    offset += dims
        else:
            self.stage2_slices_ = []

        mask = np.isin(y, self.merged_present_)
        X2 = self._select_stage2(X[mask])
        y2 = y[mask]

        c2 = self.C if self.stage2_C is None else self.stage2_C
        stage2_clf = SoftVoteClassifier(
            blocks=rel_blocks or None,
            C=c2,
            pca_components=60,
            pca_min_dims=1000,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        if self.stage2_equalize or self.stage2_weights is not None:
            self.stage2_ = Pipeline([
                ("weight", BlockWeighter(
                    blocks=rel_blocks or None,
                    equalize=self.stage2_equalize,
                    weights=self.stage2_weights,
                )),
                ("clf", stage2_clf),
            ])
        else:
            self.stage2_ = stage2_clf
        self.stage2_.fit(X2, y2)
        return self

    def predict_proba(self, X):
        p1 = self.stage1_.predict_proba(X)
        if self.stage2_ is None:
            return p1

        p2 = self.stage2_.predict_proba(self._select_stage2(X))
        s1_idx = {c: i for i, c in enumerate(self.stage1_.classes_)}
        s2_idx = {c: i for i, c in enumerate(self.stage2_.classes_)}
        merged_prob = p1[:, s1_idx[0]]

        probs = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
        for col, c in enumerate(self.classes_):
            if c in s2_idx:
                probs[:, col] = merged_prob * p2[:, s2_idx[c]]
            else:
                probs[:, col] = p1[:, s1_idx[self.other_to_coarse_[c]]]
        return probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_model(kind="svm", pca=None, feature=DEFAULT_FEATURE):
    """scaler -> block weighter -> (optional PCA) -> classifier, as ONE sklearn Pipeline.
    pca: None, or a float in (0,1) = fraction of variance to keep.
    Fitting everything inside the Pipeline means CV never leaks validation statistics
    into the scaler/PCA.
    """
    blocks = get_feature_blocks(feature)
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
        "soft_vote": lambda: SoftVoteClassifier(blocks=blocks),
        "hierarchical": lambda: HierarchicalClassifier(blocks=blocks),
    }
    if kind not in clfs:
        raise ValueError(f"unknown model {kind!r}; choose from {list(clfs)}")
    steps = [
        ("scale", StandardScaler()),
        ("weight", BlockWeighter(blocks=blocks)),
    ]
    if pca:
        steps.append(("pca", PCA(n_components=pca, svd_solver="full", random_state=SEED)))
    steps.append(("clf", clfs[kind]()))
    return Pipeline(steps)
