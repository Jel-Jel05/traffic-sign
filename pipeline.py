"""Glues the modules together. Used by BOTH train.py and predict.py so they can never diverge.
Owner: Member D. Only add/remove feature blocks here after the val F1 says it helps.
"""
import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from threadpoolctl import threadpool_limits
from feature_extraction.canonical_features import (
    CLEAN_HOG_COLOR_CANONICAL_GROUPS,
    CLEAN_HOG_COLOR_CANONICAL_V2_GROUPS,
    CLEAN_HOG_COLOR_CORE_CANONICAL_GROUPS,
    CLEAN_HOG_COLOR_CORE_CANONICAL_V2_GROUPS,
    HOG_COLOR_CANONICAL_GROUPS,
    canonical_only,
    clean_hog_color_canonical,
    clean_hog_color_canonical_v2,
    clean_hog_color_core_canonical,
    clean_hog_color_core_canonical_v2,
    clean_hog_hist_canonical,
    clean_plus_all3,
    clean_plus_digit_hog,
    clean_plus_gabor,
    clean_plus_lbp,
    cropped_hog_hist_canonical,
    get_feature_blocks,
    hog_color_canonical,
    hog_hist_canonical,
    hog_hist_masked,
    inner_hog_hist_canonical,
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
    "inner_hog_hist_canonical": inner_hog_hist_canonical,
    "hog_hist_canonical": hog_hist_canonical,
    "hog_color_canonical": hog_color_canonical,
    "clean_hog_color_canonical": clean_hog_color_canonical,
    "clean_hog_color_core_canonical": clean_hog_color_core_canonical,
    "clean_hog_color_canonical_v2": clean_hog_color_canonical_v2,
    "clean_hog_color_core_canonical_v2": clean_hog_color_core_canonical_v2,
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
    "hog_color_canonical",
    "clean_hog_color_canonical",
    "clean_hog_color_core_canonical",
    "clean_hog_color_canonical_v2",
    "clean_hog_color_core_canonical_v2",
    "cropped_hog_hist_canonical",
    "masked_hog_hist_canonical",
    "clean_hog_hist_canonical",
    "clean_plus_digit_hog",
    "clean_plus_lbp",
    "clean_plus_gabor",
    "clean_plus_all3",
}
DEFAULT_FEATURE = "hog_hist_clean"

# Default per-group weights for block-balanced scaling.
DEFAULT_BLOCK_WEIGHTS = {
    "color": 0.35,
    "core_color": 0.20,
    "hist": 0.35,
    "hog": 1.0,
    "inner_hog": 0.73,
    "digit": 1.0,
    "left_digit_hog": 1.0,
    "inner_struct": 1.0,
}
FEATURE_GROUPS = {
    "hog_color_canonical": HOG_COLOR_CANONICAL_GROUPS,
    "clean_hog_color_canonical": CLEAN_HOG_COLOR_CANONICAL_GROUPS,
    "clean_hog_color_core_canonical": CLEAN_HOG_COLOR_CORE_CANONICAL_GROUPS,
    "clean_hog_color_canonical_v2": CLEAN_HOG_COLOR_CANONICAL_V2_GROUPS,
    "clean_hog_color_core_canonical_v2": CLEAN_HOG_COLOR_CORE_CANONICAL_V2_GROUPS,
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


DEFAULT_MERGE_GROUPS = ((0, 1), (3, 6))
DEFAULT_STAGE2_BLOCKS = {
    (0, 1): ("inner_hog", "digit", "left_digit_hog"),
    (3, 6): ("hog", "inner_hog", "inner_struct"),
}


class HierarchicalClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage classifier: coarse SoftVote, then fine specialists on ``merge_groups``."""

    def __init__(
        self,
        blocks=None,
        stage2_blocks=None,
        merge_groups=DEFAULT_MERGE_GROUPS,
        merge_classes=None,
        C=0.1,
        stage2_equalize=True,
        stage2_weights=None,
        stage2_C=1.0,
        max_iter=2000,
        random_state=SEED,
    ):
        self.blocks = blocks
        self.stage2_blocks = stage2_blocks
        self.merge_groups = merge_groups
        self.merge_classes = merge_classes
        self.C = C
        self.stage2_equalize = stage2_equalize
        self.stage2_weights = stage2_weights
        self.stage2_C = stage2_C
        self.max_iter = max_iter
        self.random_state = random_state

    def _resolve_groups(self):
        if self.merge_classes is not None:
            groups = (tuple(self.merge_classes),)
        elif self.merge_groups is None:
            groups = ()
        else:
            groups = tuple(tuple(g) for g in self.merge_groups)

        seen = set()
        for g in groups:
            overlap = seen.intersection(g)
            if overlap:
                raise ValueError(f"merge_groups must be pairwise disjoint; overlap on {sorted(overlap)}")
            seen.update(g)
        return groups

    def _blocks_for_group(self, group):
        if self.stage2_blocks is None:
            return DEFAULT_STAGE2_BLOCKS.get(group)
        if isinstance(self.stage2_blocks, dict):
            return self.stage2_blocks.get(group, DEFAULT_STAGE2_BLOCKS.get(group))
        return tuple(self.stage2_blocks)

    @staticmethod
    def _value_for_group(val, group, default=None):
        if isinstance(val, dict):
            return val.get(group, default)
        return default if val is None else val

    def _select_stage2(self, X, group):
        slices = self.stage2_slices_[group]
        if not slices:
            return X
        return np.hstack([X[:, sl] for sl in slices])

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.sort(np.unique(y))
        groups = self._resolve_groups()

        self.active_groups_ = []
        self.group_present_ = {}
        for g in groups:
            gp = tuple(c for c in self.classes_ if c in g)
            if len(gp) >= 2:
                self.active_groups_.append(g)
                self.group_present_[g] = gp

        merged_all = {c for gp in self.group_present_.values() for c in gp}
        self.other_classes_ = [c for c in self.classes_ if c not in merged_all]

        if not self.active_groups_:
            self.stage1_ = SoftVoteClassifier(
                blocks=self.blocks,
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.random_state,
            ).fit(X, y)
            self.stage2_models_ = {}
            self.stage2_slices_ = {}
            self.class_to_group_ = {}
            return self

        self.group_to_coarse_ = {g: idx for idx, g in enumerate(self.active_groups_)}
        offset = len(self.active_groups_)
        self.other_to_coarse_ = {
            c: offset + idx for idx, c in enumerate(self.other_classes_)
        }
        self.class_to_group_ = {
            c: g for g, gp in self.group_present_.items() for c in gp
        }
        y_coarse = np.array(
            [
                self.group_to_coarse_[self.class_to_group_[c]]
                if c in self.class_to_group_
                else self.other_to_coarse_[c]
                for c in y
            ],
            dtype=int,
        )
        self.stage1_ = SoftVoteClassifier(
            blocks=self.blocks,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(X, y_coarse)

        self.stage2_models_ = {}
        self.stage2_slices_ = {}
        for g in self.active_groups_:
            target_blocks = self._blocks_for_group(g)
            slices = []
            rel_blocks = []
            if self.blocks:
                rel_off = 0
                for name, sl in self.blocks:
                    if target_blocks is None or name in target_blocks:
                        slices.append(sl)
                        dims = sl.stop - sl.start
                        rel_blocks.append((name, slice(rel_off, rel_off + dims)))
                        rel_off += dims
            self.stage2_slices_[g] = slices

            mask = np.isin(y, self.group_present_[g])
            X2 = self._select_stage2(X[mask], g)
            y2 = y[mask]

            c2 = self._value_for_group(self.stage2_C, g, default=self.C)
            w2 = self._value_for_group(self.stage2_weights, g, default=None)
            stage2_clf = SoftVoteClassifier(
                blocks=rel_blocks or None,
                C=c2,
                pca_components=60,
                pca_min_dims=1000,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
            if self.stage2_equalize or w2 is not None:
                model2 = Pipeline([
                    ("weight", BlockWeighter(
                        blocks=rel_blocks or None,
                        equalize=self.stage2_equalize,
                        weights=w2,
                    )),
                    ("clf", stage2_clf),
                ])
            else:
                model2 = stage2_clf
            model2.fit(X2, y2)
            self.stage2_models_[g] = model2
        return self

    def predict_proba(self, X):
        p1 = self.stage1_.predict_proba(X)
        if not self.stage2_models_:
            return p1

        s1_idx = {c: i for i, c in enumerate(self.stage1_.classes_)}
        p2_map = {
            g: self.stage2_models_[g].predict_proba(self._select_stage2(X, g))
            for g in self.active_groups_
        }
        s2_idx_map = {
            g: {c: i for i, c in enumerate(self.stage2_models_[g].classes_)}
            for g in self.active_groups_
        }

        probs = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
        for col, c in enumerate(self.classes_):
            if c in self.class_to_group_:
                g = self.class_to_group_[c]
                probs[:, col] = (
                    p1[:, s1_idx[self.group_to_coarse_[g]]]
                    * p2_map[g][:, s2_idx_map[g][c]]
                )
            else:
                probs[:, col] = p1[:, s1_idx[self.other_to_coarse_[c]]]
        return probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _sharpen_proba(probs, temperature):
    """Apply temperature scaling to class probabilities (T=1.0 is identity)."""
    t = float(temperature)
    if abs(t - 1.0) < 1e-6:
        return probs
    lp = np.log(np.clip(probs, 1e-7, 1.0)) / t
    lp -= lp.max(axis=1, keepdims=True)
    exp_p = np.exp(lp)
    return exp_p / np.maximum(exp_p.sum(axis=1, keepdims=True), 1e-12)


class MultiFamilyEnsemble(ClassifierMixin, BaseEstimator):
    """Four-family classical ensemble sharing one outer scaler and one PCA(400) basis:
      1) HierarchicalClassifier (SoftVote L2-LR + Block-PCA HGB + Stage-2 digit specialist)
      2) Flat 5-class full-dim L2-LogisticRegression on shape+color projection (digit downweighted)
      3) Calibrated RBF-SVM on clean PCA(400) projection (unpolluted by binary digit noise)
      4) Shrinkage-LDA on clean PCA(400) + lossless raw digit & left_digit_hog blocks
    """

    def __init__(
        self,
        blocks=None,
        merge_groups=DEFAULT_MERGE_GROUPS,
        stage2_blocks=None,
        hier_C=0.0001,
        stage2_C=0.005,
        stage2_equalize=False,
        lr_C=0.0001,
        pca_components=400,
        svm_C=5.0,
        digit_scale=0.0,
        inner_struct_scale=0.0,
        ldh_scale=0.3,
        w_hier=0.45,
        w_lr=0.30,
        w_svm=0.15,
        w_lda=0.10,
        lda_temp=2.0,
        lda_balanced=True,
        c0_boost=1.0,
        max_iter=2000,
        random_state=SEED,
    ):
        self.blocks = blocks
        self.merge_groups = merge_groups
        self.stage2_blocks = stage2_blocks
        self.hier_C = hier_C
        self.stage2_C = stage2_C
        self.stage2_equalize = stage2_equalize
        self.lr_C = lr_C
        self.pca_components = pca_components
        self.svm_C = svm_C
        self.digit_scale = digit_scale
        self.inner_struct_scale = inner_struct_scale
        self.ldh_scale = ldh_scale
        self.w_hier = w_hier
        self.w_lr = w_lr
        self.w_svm = w_svm
        self.w_lda = w_lda
        self.lda_temp = lda_temp
        self.lda_balanced = lda_balanced
        self.c0_boost = c0_boost
        self.max_iter = max_iter
        self.random_state = random_state

    def _build_masks(self, n_features):
        clean_mask = np.ones(n_features, dtype=np.float32)
        lda_raw_slices = []
        if self.blocks:
            for name, sl in self.blocks:
                if name == "digit":
                    clean_mask[sl] = np.float32(self.digit_scale)
                    lda_raw_slices.append(sl)
                elif name == "inner_struct":
                    clean_mask[sl] = np.float32(self.inner_struct_scale)
                    lda_raw_slices.append(sl)
                elif name == "left_digit_hog":
                    clean_mask[sl] = np.float32(self.ldh_scale)
                    lda_raw_slices.append(sl)
        return clean_mask, lda_raw_slices

    def _lda_input(self, P_clean, Z):
        if not self.lda_raw_slices_:
            return P_clean
        raw_parts = [Z[:, sl] for sl in self.lda_raw_slices_]
        return np.hstack([P_clean, *raw_parts]).astype(np.float32)

    def fit(self, X, y):
        Z = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.sort(np.unique(y))
        self.clean_mask_, self.lda_raw_slices_ = self._build_masks(Z.shape[1])

        self.hier_ = HierarchicalClassifier(
            blocks=self.blocks,
            stage2_blocks=self.stage2_blocks,
            merge_groups=self.merge_groups,
            C=self.hier_C,
            stage2_C=self.stage2_C,
            stage2_equalize=self.stage2_equalize,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(Z, y)

        Z_clean = Z * self.clean_mask_[None, :]
        self.flat_lr_ = LogisticRegression(
            C=self.lr_C,
            max_iter=self.max_iter,
            class_weight="balanced",
            random_state=self.random_state,
        ).fit(Z_clean, y)

        n_comp = min(int(self.pca_components), Z_clean.shape[0], Z_clean.shape[1])
        self.pca_ = PCA(
            n_components=n_comp,
            svd_solver="randomized",
            random_state=self.random_state,
        ).fit(Z_clean)
        self.pca_.components_ = self.pca_.components_.astype(np.float32)
        self.pca_.mean_ = self.pca_.mean_.astype(np.float32)
        P_clean = self.pca_.transform(Z_clean).astype(np.float32)
        del Z_clean

        self.svm_ = CalibratedClassifierCV(
            SVC(
                kernel="rbf",
                C=self.svm_C,
                gamma="scale",
                class_weight="balanced",
                random_state=self.random_state,
            ),
            cv=3,
            method="sigmoid",
            ensemble=False,
        ).fit(P_clean, y)

        X_lda = self._lda_input(P_clean, Z)
        priors = [1.0 / len(self.classes_)] * len(self.classes_) if self.lda_balanced else None
        self.lda_ = LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto", priors=priors
        ).fit(X_lda, y)
        return self

    def predict_proba(self, X):
        Z = np.asarray(X, dtype=np.float32)
        Z_clean = Z * self.clean_mask_[None, :]
        P_clean = self.pca_.transform(Z_clean).astype(np.float32)
        X_lda = self._lda_input(P_clean, Z)

        p_hier = self.hier_.predict_proba(Z).astype(np.float64)
        p_lr = self.flat_lr_.predict_proba(Z_clean).astype(np.float64)
        p_svm = self.svm_.predict_proba(P_clean).astype(np.float64)
        p_lda = _sharpen_proba(self.lda_.predict_proba(X_lda).astype(np.float64), self.lda_temp)

        total = float(self.w_hier) + float(self.w_lr) + float(self.w_svm) + float(self.w_lda)
        probs = (
            float(self.w_hier) * p_hier
            + float(self.w_lr) * p_lr
            + float(self.w_svm) * p_svm
            + float(self.w_lda) * p_lda
        ) / max(total, 1e-12)

        boost = float(self.c0_boost)
        if abs(boost - 1.0) > 1e-6 and 0 in self.classes_:
            c0_idx = int(np.where(self.classes_ == 0)[0][0])
            probs[:, c0_idx] *= boost
            probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        return probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ------------ model ------------
def build_model(kind="svm", pca=None, scaler="standard", feature=None):
    """scaler -> (optional BlockWeighter/PCA) -> classifier, as ONE sklearn Pipeline.
    pca: None, float in (0,1) = variance fraction, or int >= 1 = fixed components.
    scaler: "standard" (default), "safe_std", "block_l2", or "block_safe_std".
    Fitting everything inside the Pipeline means CV never leaks validation statistics
    into the scaler/PCA.
    """
    blocks = get_feature_blocks(feature) if feature else None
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
        "soft_vote": lambda: SoftVoteClassifier(blocks=blocks),
        "hierarchical": lambda: HierarchicalClassifier(blocks=blocks),
        "multi_family": lambda: MultiFamilyEnsemble(blocks=blocks, random_state=SEED),
    }
    if kind not in clfs:
        raise ValueError(f"unknown model {kind!r}; choose from {list(clfs)}")
    if scaler == "standard":
        steps = [
            ("scale", StandardScaler()),
            ("weight", BlockWeighter(blocks=blocks)),
        ]
    elif scaler in ("safe_std", "block_l2", "block_safe_std"):
        groups = FEATURE_GROUPS.get(feature) or (dict(blocks) if blocks else None)
        steps = [
            ("scale", BlockNormalizer(mode=scaler, groups=groups, weights=dict(DEFAULT_BLOCK_WEIGHTS))),
        ]
    else:
        raise ValueError(f"unknown scaler {scaler!r}")
    if pca:
        if pca >= 1:
            steps.append(("pca", PCA(n_components=int(pca), svd_solver="randomized", random_state=SEED)))
        else:
            steps.append(("pca", PCA(n_components=pca, svd_solver="full", random_state=SEED)))
    steps.append(("clf", clfs[kind]()))
    return Pipeline(steps)
