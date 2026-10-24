"""
Filter the official GTSRB test set (Test/ + Test.csv, 43 classes) down to the 5 project classes.

Step 1 - VERIFY the GTSRB->project class mapping from data instead of assuming it:
         every GTSRB test class is compared with our training set using HOG nearest
         neighbours. The GTSRB class whose images are closest to each project class
         (and is mostly assigned to it) is the match.
Step 2 - copy the matching test images to Test_filtered/ and write
         Test_filtered.csv  (file_name,class,gtsrb_class,width,height,roi_x1,roi_y1,roi_x2,roi_y2)
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "Training Set"
TEST_DIR = ROOT / "Test"
TEST_CSV = ROOT / "Test.csv"
OUT_DIR = ROOT / "Test_filtered"
OUT_CSV = ROOT / "Test_filtered.csv"
REPORT = ROOT / "analysis" / "output" / "test_filter_report.md"

# Hypothesis from Phase 1 (filename structure, track counts, visual content); verified below.
EXPECTED = {0: 0, 1: 1, 10: 2, 11: 3, 35: 4}  # GTSRB id -> project label


def feat(path: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
    return hog(g, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2-Hys")


def main():
    lines = []
    test = pd.read_csv(TEST_CSV)
    test["file_name"] = test.Path.str.split("/").str[-1]
    lines.append(f"Test.csv rows: {len(test)}; GTSRB classes: {test.ClassId.nunique()}")

    # Part 1 - how do we compare signs? HOG describes their edges.
    # We keep the cached features so we do not calculate everything again.
    training_paths, training_labels = [], []
    for cdir in sorted(TRAIN.iterdir()):
        for p in sorted(cdir.glob("*.png")):
            training_paths.append(p)
            training_labels.append(int(cdir.name))
    training_labels = np.array(training_labels)
    cache = ROOT / "analysis" / "output" / "hog32_cache.npz"
    if cache.exists():
        z = np.load(cache)
        training_features, test_features = z["Xtr"], z["Xte"]
    else:
        training_features = np.array([feat(p) for p in training_paths])
        test_features = np.array([feat(TEST_DIR / f) for f in test.file_name])
        np.savez_compressed(cache, training_features=training_features, test_features=test_features)
    neighbors = NearestNeighbors(n_neighbors=5).fit(training_features)

    # ---- every GTSRB test class: where do its images land, and how close are they?
    neighbor_distances, neighbor_indices = neighbors.kneighbors(test_features)
    predicted_labels = np.array([np.bincount(training_labels[i], minlength=5).argmax() for i in neighbor_indices])
    test["nn_dist"] = neighbor_distances.mean(1)
    test["nn_label"] = predicted_labels

    rows = []
    for cid, g in test.groupby("ClassId"):
        frac = np.bincount(g.nn_label, minlength=5) / len(g)
        rows.append({"gtsrb": cid, "n": len(g), "mean_nn_dist": g.nn_dist.mean(),
                     **{f"vote_{k}": frac[k] for k in range(5)}})
    cls = pd.DataFrame(rows).sort_values("mean_nn_dist")
    lines.append("\nAll 43 GTSRB test classes: mean HOG 5-NN distance to our training set and share of"
                 " votes for each project label (sorted by distance):")
    lines.append(cls.to_string(index=False, float_format="%.3f"))

    # PRIMARY evidence: training filenames are '<GTSRB ClassId>_<track>_<frame>.png', so the
    # folder -> GTSRB id mapping can be read directly. (A 5-class kNN vote cannot be used to pick
    # the mapping: it has no 'none of these' option, e.g. every GTSRB triangle votes 100% for label 3.)
    chosen = {}
    for p, lab in zip(training_paths, training_labels):
        gid = int(p.name.split("_")[0])
        if chosen.setdefault(gid, int(lab)) != int(lab):
            raise ValueError(f"GTSRB id {gid} appears in two project folders")
    lines.append(f"\nMapping from training filenames (GTSRB -> project): {chosen}")
    lines.append(f"Matches Phase-1 hypothesis {EXPECTED}: {chosen == EXPECTED}")
    
    # SECONDARY evidence: mean HOG distance of the chosen class vs its look-alikes
    d = cls.set_index("gtsrb")["mean_nn_dist"]
    for a, b in [(10, 16), (10, 9), (11, 12), (11, 28), (0, 1)]:
        lines.append(f"  look-alike check GTSRB {a} vs {b}: mean NN dist {d[a]:.3f} vs {d[b]:.3f}")
    if chosen != EXPECTED:
        lines.append("WARNING: filename mapping differs from Phase-1 hypothesis - inspect manually.")

    # ---- filter + copy
    mapping = chosen
    sel = test[test.ClassId.isin(mapping)].copy()
    sel["class"] = sel.ClassId.map(mapping)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir()
    for f in sel.file_name:
        shutil.copy2(TEST_DIR / f, OUT_DIR / f)
    out = sel.rename(columns={"ClassId": "gtsrb_class", "Width": "width", "Height": "height",
                              "Roi.X1": "roi_x1", "Roi.Y1": "roi_y1", "Roi.X2": "roi_x2", "Roi.Y2": "roi_y2"})
    out = out[["file_name", "class", "gtsrb_class", "width", "height", "roi_x1", "roi_y1", "roi_x2", "roi_y2"]]
    out.to_csv(OUT_CSV, index=False)
    counts = out["class"].value_counts().sort_index()
    lines.append(f"\nFiltered test images: {len(out)} -> {OUT_DIR.name}/ ; per project class: {counts.to_dict()}")
    lines.append(f"Class share test vs train (%): " + ", ".join(
        f"{k}: {100*counts[k]/len(out):.1f} vs {100*(training_labels==k).mean():.1f}" for k in range(5)))

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
