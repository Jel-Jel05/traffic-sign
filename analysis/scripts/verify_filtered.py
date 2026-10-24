"""Independent check of Test_filtered/ against the official Test.csv (ClassId column)."""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GTSRB_TO_PROJECT_LABEL = {0: 0, 1: 1, 10: 2, 11: 3, 35: 4}  # GTSRB ClassId -> project label

# Part 1 - WHAT should be here? Start with the official labels.
official_labels = pd.read_csv(ROOT / "Test.csv")
official_labels["file_name"] = official_labels.Path.str.split("/").str[-1]
expected = official_labels[official_labels.ClassId.isin(GTSRB_TO_PROJECT_LABEL)]
files = sorted(p.name for p in (ROOT / "Test_filtered").glob("*.png"))
filtered_labels = pd.read_csv(ROOT / "Test_filtered.csv")

print("Rows in Test.csv per wanted ClassId:", expected.ClassId.value_counts().sort_index().to_dict())
print("Files in Test_filtered:", len(files), "| expected:", len(expected))
print("Missing files:", len(set(expected.file_name) - set(files)), "| extra files:", len(set(files) - set(expected.file_name)))

# Same file count? wait that does not tell us if the labels are right.
matched_labels = filtered_labels.merge(official_labels[["file_name", "ClassId"]], on="file_name")
print("Labels consistent with Test.csv ClassId:", bool((matched_labels.ClassId.map(GTSRB_TO_PROJECT_LABEL) == matched_labels["class"]).all()))
print("Project label counts:", filtered_labels["class"].value_counts().sort_index().to_dict())

# Part 2 - let us SEE the images too. Counts alone cannot show a wrong sign.
figure, axes = plt.subplots(5, 10, figsize=(12, 6.5))
for project_label in range(5):
    # WHY a fixed seed? So we see the same examples when we run this again.
    for axis, file_name in zip(axes[project_label], filtered_labels[filtered_labels["class"] == project_label].sample(10, random_state=0).file_name):
        image = cv2.imdecode(np.fromfile(str(ROOT / "Test_filtered" / file_name), np.uint8), cv2.IMREAD_COLOR)
        axis.imshow(cv2.cvtColor(cv2.resize(image, (64, 64)), cv2.COLOR_BGR2RGB))
        axis.set_title(f"{project_label}: {file_name}", fontsize=6)
    for axis in axes[project_label]:
        axis.axis("off")

# OpenCV uses BGR, matplotlib wants RGB. The conversion above keeps the colours right.
figure.tight_layout()
figure.savefig(ROOT / "analysis" / "output" / "test_filtered_samples.png", dpi=100)

plt.close(figure)
