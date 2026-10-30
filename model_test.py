"""STANDALONE model test . Does NOT use preprocess/segment/feature stubs.

Question it answers: "How good is an SVM (RBF) on plain HOG + HSV color features,
with PCA in front, using the shared train/val split?"
It is our FLOOR: later work from A, B and C should beat this number.

    python model_test.py --data data
    python model_test.py --data data --pca 0.99 --C 10

Pipeline:  image -> [HOG shape/edges + HSV color histogram] -> StandardScaler -> PCA -> SVM(RBF)
"""

import argparse
import json
import time

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import IMG_SIZE, SEED, load_image, load_labeled_dataset
from evaluate import report

def hog_hsv_features(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # HOG: describes edge DIRECTIONS in small cells (digit strokes, icon outlines, borders).
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    hog_vec = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)

    # HSV histograms: describe COLOR (red vs blue vs white/black), robust to brightness.
    # Each histogram sums to 1, so image size does not change the numbers.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hists = []
    for channel, bins, upper in ((0, 18, 180), (1, 8, 256), (2, 8, 256)):
        h = cv2.calcHist([hsv], [channel], None, [bins], [0, upper]).ravel()
        hists.append(h / (h.sum() + 1e-6))

    return np.concatenate([hog_vec] + hists).astype(np.float32)


def featurize(paths):
    """Turn a list of image paths into a feature matrix (one row per image)."""
    rows = []
    for p in paths:
        img = load_image(p)
        if img is None:
            raise RuntimeError(f"cannot read {p}")
        rows.append(hog_hsv_features(img))
    return np.array(rows)


def build_model(pca_variance, C):
    return make_pipeline(
        StandardScaler(),  # put HOG and color on the same scale first
        PCA(n_components=pca_variance, # keep enough components for this share of variance
            svd_solver="full", random_state=SEED),
        SVC(C=C, kernel="rbf", gamma="scale",
            class_weight="balanced", # Speed 20 is rare; don't let the SVM ignore it
            random_state=SEED),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="labeled dataset folder")
    ap.add_argument("--pca", type=float, default=0.95, help="PCA variance to keep (0-1)")
    ap.add_argument("--C", type=float, default=10.0, help="SVM strictness")
    args = ap.parse_args()

    names, paths, labels = load_labeled_dataset(args.data)
    folds = json.load(open("folds.json"))
    train_set, val_set = set(folds["train"]), set(folds["val"])
    tr = [i for i, n in enumerate(names) if n in train_set]
    va = [i for i, n in enumerate(names) if n in val_set]

    t0 = time.time()
    X_tr = featurize([paths[i] for i in tr]); y_tr = labels[tr]
    X_va = featurize([paths[i] for i in va]); y_va = labels[va]
    print(f"features: {X_tr.shape[1]} per image ({time.time() - t0:.0f}s)")

    model = build_model(args.pca, args.C).fit(X_tr, y_tr)
    print(f"PCA kept {model.named_steps['pca'].n_components_} of {X_tr.shape[1]} dimensions")

    report(y_va, model.predict(X_va), f"VALIDATION (PCA={args.pca}, C={args.C})")


if __name__ == "__main__":
    main()