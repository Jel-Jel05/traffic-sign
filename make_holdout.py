"""Split the labeled data into a TRAIN part and a hidden TEST part, to simulate the autograder.
Run once. The split is by track (all frames of one physical sign stay on the same side),
stratified by class, and fixed by SEED, so re-running gives the same split.

Usage: python make_holdout.py --data data --out data_holdout --test-frac 0.15 [--fold 3]

--fold picks which of the round(1/test_frac) grouped folds becomes the test set. Class 0 has
only 7 tracks, so every fold holds exactly ONE class-0 track and the test score for class 0
depends on which track that is. Fold 0 holds track 00000_00004, whose frames are all >= 59 px
tall, much easier than the rest (train recall on frames >= 60 px is 1.00, on < 35 px 0.24).
Default fold 3 holds 00000_00005 (27-108 px, 12 frames < 35 px), a typical track.

Output:
  <out>/train/<class>/*.png   same layout as data/, use it with train.py --data
  <out>/test/images/*.png     flat folder with no labels, give it to predict.py
  <out>/test/labels.csv       answer key (file_name,class), only for scoring
"""
import argparse
import csv
import os
import shutil

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASS_NAMES, SEED, load_labeled_dataset
from make_folds import group_of


def split_by_track(names, labels, test_frac, fold=3):
    """Return a boolean mask, True = test. Uses fold `fold` of a grouped stratified K-fold."""
    n_splits = max(2, round(1 / test_frac))
    groups = [group_of(n) for n in names]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    if not 0 <= fold < n_splits:
        raise SystemExit(f"--fold must be in 0..{n_splits - 1}")
    _, test_idx = list(sgkf.split(names, labels, groups))[fold]
    is_test = np.zeros(len(names), dtype=bool)
    is_test[test_idx] = True

    # No track may be on both sides.
    side = {}
    for g, t in zip(groups, is_test):
        assert side.setdefault(g, t) == t, f"track {g} is in both train and test"
    return is_test


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="labeled data folder (data/<class>/*.png)")
    ap.add_argument("--out", default="data_holdout")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--fold", type=int, default=3,
                    help="which grouped fold becomes the test set (see docstring)")
    ap.add_argument("--force", action="store_true", help="delete --out first if it exists")
    args = ap.parse_args()

    if os.path.exists(args.out):
        if not args.force:
            raise SystemExit(f"{args.out} exists; pass --force to rebuild it")
        shutil.rmtree(args.out)

    names, paths, labels = load_labeled_dataset(args.data)
    is_test = split_by_track(names, labels, args.test_frac, args.fold)

    test_img_dir = os.path.join(args.out, "test", "images")
    os.makedirs(test_img_dir)
    rows = []
    for name, path, label, t in zip(names, paths, labels, is_test):
        if t:
            flat = os.path.basename(name)            # file names are unique across classes
            shutil.copy2(path, os.path.join(test_img_dir, flat))
            rows.append((flat, int(label)))
        else:
            dst = os.path.join(args.out, "train", name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(path, dst)

    assert len(rows) == len({r[0] for r in rows}), "two test images share a file name"
    with open(os.path.join(args.out, "test", "labels.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_name", "class"])
        w.writerows(sorted(rows))

    # Sanity table: images (tracks) per class on each side.
    groups = np.array([group_of(n) for n in names])
    print(f"{'class':<26}{'train':>14}{'test':>14}")
    for c in sorted(CLASS_NAMES):
        line = f"{c} {CLASS_NAMES[c]:<24}"
        for side in (~is_test, is_test):
            m = side & (labels == c)
            line += f"{m.sum():>8} ({len(set(groups[m])):>3})"
        print(line)
    print(f"total: train {int((~is_test).sum())}, test {int(is_test.sum())} "
          f"({is_test.mean():.1%}) -> {args.out}   [numbers in brackets = tracks]")