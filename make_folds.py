"""Create the ONE shared stratified train/val split. Run once, commit folds.json, never regenerate.
Usage: python make_folds.py --data path/to/train_data
"""
import argparse
import json
from collections import Counter

from sklearn.model_selection import StratifiedGroupKFold

from common import SEED, group_of, load_labeled_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="path to the labeled training folder")
ap.add_argument("--splits", type=int, default=5,
                help="number of folds; one fold (1/splits of the signs) becomes validation")
args = ap.parse_args()

names, _, labels = load_labeled_dataset(args.data)
groups = [group_of(n) for n in names]

skf = StratifiedGroupKFold(n_splits=args.splits, shuffle=True, random_state=SEED)
train_idx, val_idx = next(skf.split(names, labels, groups))  # first fold = validation

train_names = sorted(names[i] for i in train_idx)
val_names = sorted(names[i] for i in val_idx)

with open("folds.json", "w") as f:
    json.dump({"train": train_names, "val": val_names}, f, indent=1)

by_class = lambda ns: sorted(Counter(n.split("/")[0] for n in ns).items())
print(f"train={len(train_names)}  val={len(val_names)}  -> folds.json")
print("train per class:", by_class(train_names))
print("val   per class:", by_class(val_names))
print("val signs per class:",
      sorted(Counter(g.split("_")[0] for g in {group_of(n) for n in val_names}).items()))