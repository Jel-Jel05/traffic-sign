"""Create the ONE shared stratified train/val split. Run once, commit folds.json, never regenerate.
Usage: python make_folds.py --data path/to/train_data
"""
import argparse
import json

from sklearn.model_selection import train_test_split

from common import SEED, load_labeled_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="path to the labeled training folder")
ap.add_argument("--val-size", type=float, default=0.2,
                help="fraction of images kept for validation (0.2 = 20%%)")
args = ap.parse_args()

names, _, labels = load_labeled_dataset(args.data)


train_names, val_names = train_test_split(
    names, test_size=args.val_size, stratify=labels, random_state=SEED
)

with open("folds.json", "w") as f:
    json.dump({"train": sorted(train_names), "val": sorted(val_names)}, f, indent=1)

print(f"train={len(train_names)}  val={len(val_names)}  -> folds.json")