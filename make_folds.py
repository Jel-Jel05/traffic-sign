"""Create the ONE shared stratified train/val split. Run once, commit folds.json, never regenerate.
Usage: python make_folds.py --data path/to/train_data
"""
import argparse
import json
import os
from collections import Counter

from sklearn.model_selection import StratifiedGroupKFold

from common import CLASS_NAMES, SEED, load_labeled_dataset

def group_of(name):
    parts = os.path.basename(name).split("_")
    return "_".join(parts[:2]) if len(parts) >= 3 else name

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to the labeled training folder")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    names, _, labels = load_labeled_dataset(args.data)
    groups = [group_of(n) for n in names]

    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    fold_of = {}
    for k, (_, va) in enumerate(sgkf.split(names, labels, groups)):
        for i in va:
            fold_of[names[i]] = k

    with open("folds.json", "w") as f:
        json.dump({"n_folds": args.folds, "seed": SEED, "fold_of": dict(sorted(fold_of.items()))}, f, indent=1)

    # Sanity table: images per class per fold, and no group may appear in two folds.
    for k in range(args.folds):
        c = Counter(int(labels[i]) for i, n in enumerate(names) if fold_of[n] == k)
        print(f"fold {k}: " + "  ".join(f"{CLASS_NAMES[c_]}={c.get(c_, 0)}" for c_ in sorted(CLASS_NAMES)))
    g2f = {}
    for n in names:
        assert g2f.setdefault(group_of(n), fold_of[n]) == fold_of[n], "group split across folds!"
    print(f"{len(names)} images, {len(set(groups))} groups -> folds.json")