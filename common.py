"""Shared contract: constants and data loading. EVERYONE imports from here.
Do not change signatures here without telling the whole team.
"""
import csv
import os

import cv2
import numpy as np

IMG_SIZE = 128
CLASS_NAMES = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "No Heavy Trucks",
    3: "Priority at Intersection",
    4: "Go Straight",
}
FALLBACK_CLASS = 0
SEED = 42

def list_pngs(folder):
    """Only files ending in .png, sorted for determinism."""
    return sorted(f for f in os.listdir(folder) if f.endswith(".png"))

def group_of(name):
    """Which PHYSICAL sign a file belongs to"""
    stem = os.path.basename(name)[:-len(".png")]
    return "_".join(stem.split("_")[:2])  # "00000_00001"

def load_image(path):
    """Read an image as BGR uint8. Returns None if unreadable."""
    return cv2.imread(path, cv2.IMREAD_COLOR)

def load_image(path):
    """Read an image as BGR uint8. Returns None if unreadable."""
    return cv2.imread(path, cv2.IMREAD_COLOR)

def load_labeled_dataset(root):
    """Return (file_names, paths, labels) from the training data."""
    names, paths, labels = [], [], []
    csv_path = os.path.join(root, "labels.csv")
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                names.append(row["file_name"])
                paths.append(os.path.join(root, row["file_name"]))
                labels.append(int(row["class"]))
    else:
        for c in sorted(CLASS_NAMES):
            d = os.path.join(root, str(c))
            if not os.path.isdir(d):
                continue
            for fn in list_pngs(d):
                names.append(f"{c}/{fn}")
                paths.append(os.path.join(d, fn))
                labels.append(c)
    if not names:
        raise FileNotFoundError(f"No labeled data found under {root}.")
    return names, paths, np.array(labels)