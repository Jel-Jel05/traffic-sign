"""
Compare Training Set (augmented) with clean filtered GTSRB test images, class by class.
The difference between the two tells us what the course's augmentation did.
Optionally includes Test_augmented/ once it exists.
Outputs analysis/output/compare/compare.md and visual grids.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from measure import FLAG_COLS, NUM_COLS, flags, measure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "output" / "compare"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {0: "SL20", 1: "SL30", 2: "NoTrucks", 3: "PriorityInt", 4: "GoStraight"}


def read(p: Path):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def load_set(name: str) -> pd.DataFrame:
    rows = []
    if name == "train":
        for cdir in sorted((ROOT / "Training Set").iterdir()):
            for p in sorted(cdir.glob("*.png")):
                rows.append({"path": str(p), "label": int(cdir.name), **measure(read(p))})
    else:
        folder = ROOT / ("Test_filtered" if name == "test_clean" else "Test_augmented")
        lab = pd.read_csv(ROOT / "Test_filtered.csv").set_index("file_name")["class"]
        for p in sorted(folder.glob("*.png")):
            rows.append({"path": str(p), "label": int(lab[p.name]), **measure(read(p))})
    df = flags(pd.DataFrame(rows))
    df["set"] = name
    return df


def table(df_all: pd.DataFrame, cols, agg) -> str:
    t = df_all.groupby(["label", "set"])[cols].agg(agg)
    if agg == "mean" and cols == FLAG_COLS:
        t = t * 100
    t2 = df_all.groupby("set")[cols].agg(agg)
    if agg == "mean" and cols == FLAG_COLS:
        t2 = t2 * 100
    t2.index = pd.MultiIndex.from_tuples([("ALL", s) for s in t2.index])
    return pd.concat([t, t2]).round(2).to_string()


def main():
    sets = ["train", "test_clean"] + (["test_aug"] if (ROOT / "Test_augmented").exists() else [])
    dataset_frames = [load_set(s) for s in sets]
    df = pd.concat(dataset_frames, ignore_index=True)
    df.to_csv(OUT / f"measurements_{'_'.join(sets)}.csv", index=False)
    report_sections = [f"Sets: {sets}; counts: {df.groupby('set').size().to_dict()}",
         "\n### Flag prevalence (% images)\n" + table(df, FLAG_COLS, "mean"),
         "\n### Medians of numeric metrics\n" + table(df, NUM_COLS, "median")]
    # quantiles of brightness, the most class-dependent property
    q = df.groupby(["label", "set"]).meanY.quantile([.05, .25, .5, .75, .95]).unstack().round(1)
    report_sections.append("\n### meanY quantiles\n" + q.to_string())

    fig, axes = plt.subplots(2, 5, figsize=(18, 6))
    for lab in range(5):
        for s, c in zip(sets, ["k", "tab:green", "tab:red"]):
            d = df[(df.label == lab) & (df.set == s)]
            axes[0, lab].hist(d.meanY, bins=40, range=(0, 255), density=True, histtype="step", color=c, label=s)
            axes[1, lab].hist(np.log10(d.sharp_norm + 1e-6), bins=40, density=True, histtype="step", color=c, label=s)
        axes[0, lab].set_title(f"{NAMES[lab]} meanY", fontsize=9)
        axes[1, lab].set_title(f"{NAMES[lab]} log10 sharp_norm", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"dist_{'_'.join(sets)}.png", dpi=110)
    plt.close(fig)

    # Numbers look different? let us see WHAT changed.
    # Same seed, eight examples per class, so the comparison is repeatable.
    fig, axes = plt.subplots(5 * len(sets), 8, figsize=(10, 6.5 * len(sets) / 1.3))
    for lab in range(5):
        for si, s in enumerate(sets):
            d = df[(df.label == lab) & (df.set == s)].sample(8, random_state=1)
            for j, p in enumerate(d.path):
                ax = axes[lab * len(sets) + si, j]
                ax.imshow(cv2.cvtColor(cv2.resize(read(Path(p)), (64, 64), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB))
                ax.axis("off")
            axes[lab * len(sets) + si, 0].set_title(f"{NAMES[lab]} / {s}", fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / f"samples_{'_'.join(sets)}.png", dpi=100)
    plt.close(fig)

    # training images with constant edges (rotation fill?) for visual inspection of the fill
    constant_edge_samples = df[(df.set == "train") & df.const_edge].sample(30, random_state=0)
    fig, axes = plt.subplots(3, 10, figsize=(13, 4.5))
    for ax, p in zip(axes.ravel(), constant_edge_samples.path):
        ax.imshow(cv2.cvtColor(cv2.resize(read(Path(p)), (72, 72), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB))
        ax.axis("off")
    fig.suptitle("Training images with a constant border row/column")
    fig.tight_layout()
    fig.savefig(OUT / "train_const_edge.png", dpi=100)
    plt.close(fig)

    (OUT / f"compare_{'_'.join(sets)}.md").write_text("\n".join(report_sections), encoding="utf-8")
    print("\n".join(report_sections))


if __name__ == "__main__":
    main()
