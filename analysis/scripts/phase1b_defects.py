"""
PHASE 1b - Defect characterisation and preprocessing previews.

Reads analysis/output/phase1/per_image_stats.csv (from phase1_audit.py) and adds:
  * heuristic detectors for the overlaid defects seen in the sample grids
    (dark polygon occluders, white "rain/snow" streaks, pixelation/blockiness,
    washed-out/fog, translucent glare discs is judged visually only)
  * contrast-normalised sharpness (var Laplacian / var intensity) so that
    "blur" is not confused with "dark"
  * cross-class near-duplicate inspection
  * side-by-side previews of candidate illumination corrections
  * digit legibility (SL20 vs SL30) at candidate resolutions
Every detector has a top-k grid so its precision can be checked visually.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase1_audit import CLASS_NAMES, DATA, OUT, dhash64, grid, load_bgr, md_table

report_sections: list[str] = ["# Phase 1b - defects & preprocessing previews\n"]


def defect_scores(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hh, ww = gray.shape
    r = {}
    # Is it pixelated? Look for neighbours with EXACTLY the same value.
    # A blocky overlay repeats pixels, so this gives us candidates to inspect.
    dx = np.abs(np.diff(gray.astype(int), axis=1)) == 0
    dy = np.abs(np.diff(gray.astype(int), axis=0)) == 0
    r["eq_neigh_frac"] = float((dx.mean() + dy.mean()) / 2)

    # Dark occluder: large connected region that is much darker than the image median
    # and almost texture-free (std inside region small).
    med = np.median(gray)
    dark = (gray < min(45, 0.5 * med)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    occ = 0.0
    if n > 1:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        region = gray[lab == i]
        if region.std() < 12:
            occ = st[i, cv2.CC_STAT_AREA] / (hh * ww)
    r["occluder_frac"] = float(occ)

    # Streaks: small bright elongated blobs from a white top-hat.
    k = max(3, (min(hh, ww) // 8) | 1)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = (th > 40).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    small = [(s[2], s[3]) for s in st[1:] if 2 <= s[4] <= 0.01 * hh * ww + 6]
    r["streak_count"] = int(len(small))

    # Washed-out / fog: bright and desaturated with compressed range.
    r["washout"] = float((hsv[..., 2].mean() / 255) * (1 - hsv[..., 1].mean() / 255))

    g = gray.astype(np.float64)
    r["sharp_norm"] = float(cv2.Laplacian(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA), cv2.CV_64F).var()
                            / (g.var() + 1e-6))
    return r


def main():
    df = pd.read_csv(OUT / "per_image_stats.csv")
    rows = [defect_scores(load_bgr(p)) for p in df.path]
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)

    # ---- detector grids for visual validation
    grid(df.nlargest(30, "eq_neigh_frac"), "b_grid_pixelated.png", "Top-30 equal-neighbour fraction (pixelation)", extra="eq_neigh_frac")
    grid(df.nlargest(30, "occluder_frac"), "b_grid_occluder.png", "Top-30 dark-occluder fraction", extra="occluder_frac")
    grid(df.nlargest(30, "streak_count"), "b_grid_streaks.png", "Top-30 bright small-blob count (streaks)", extra="streak_count")
    grid(df.nlargest(30, "washout"), "b_grid_washout.png", "Top-30 washout score", extra="washout")
    grid(df.nsmallest(30, "sharp_norm"), "b_grid_blur_normalised.png",
         "Top-30 blurriest by contrast-normalised sharpness varLap/varY", extra="sharp_norm")

    # Thresholds chosen after inspecting the grids above (reported, not tuned for a model)
    df["def_pixelated"] = df.eq_neigh_frac > 0.45
    df["def_occluder"] = df.occluder_frac > 0.06
    df["def_streaks"] = df.streak_count >= 6
    df["def_washout"] = df.washout > 0.62
    df["def_blur_norm"] = df.sharp_norm < df.sharp_norm.quantile(0.05)
    defs = ["def_pixelated", "def_occluder", "def_streaks", "def_washout", "def_blur_norm",
            "is_dark", "is_overexp", "is_lowcon"]
    t = df.groupby("label")[defs].mean() * 100
    t.loc["ALL"] = df[defs].mean() * 100
    t.index = [f"{i} {CLASS_NAMES[i]}" if i != "ALL" else "ALL" for i in t.index]
    t.index.name = "class (% images, heuristic detectors)"
    report_sections.append("## Heuristic defect prevalence\nThresholds: eq_neigh_frac>0.45, occluder_frac>0.06, streak_count>=6, "
             "washout>0.62, sharp_norm < 5th percentile\n" + md_table(t, "{:.1f}"))
    df["n_defects"] = df[defs].sum(axis=1)
    report_sections.append("Images by number of flagged defects: " + str(df.n_defects.value_counts().sort_index().to_dict()))
    report_sections.append("Spearman sharp_norm~stdY=%.2f (vs raw lapvar64~stdY reported in phase1)" %
             df.sharp_norm.corr(df.stdY, method="spearman"))
    # defect per frame position: is the defect assignment random within a track?
    df["clean"] = df.n_defects == 0
    report_sections.append("Fraction of clean (no flag) frames per track: median %.2f, min %.2f, max %.2f" %
             tuple(df.groupby("track").clean.mean().agg(["median", "min", "max"])))

    # ---- visual audit: 100 random images for manual defect counting
    grid(df.sample(100, random_state=123), "b_grid_random100.png", "100 random images (for manual defect count)", cols=10)

    # ---- cross-class near-duplicates
    hashes = np.array([dhash64(cv2.cvtColor(load_bgr(p), cv2.COLOR_BGR2GRAY)) for p in df.path], dtype=np.uint64)
    pairs = []
    for i in range(len(df)):
        d = np.bitwise_count(hashes[i] ^ hashes[i + 1:])
        for j in np.nonzero(d <= 3)[0] + i + 1:
            if df.label[i] != df.label[j]:
                pairs.append((i, j))
    report_sections.append(f"Cross-class near-dup pairs: {len(pairs)}; meanY of involved images: median "
             f"{np.median(df.meanY[[p for pr in pairs for p in pr]]) if pairs else float('nan'):.1f}")
    if pairs:
        sel = pairs[:12]
        idx = [k for pr in sel for k in pr]
        grid(df.iloc[idx], "b_grid_crossclass_neardup.png", "Cross-class dHash near-duplicates (pairs side by side)", cols=8, extra="meanY")

    # ---- illumination correction preview on brightness-decile samples
    df["q"] = pd.qcut(df.meanY, 5, labels=False)
    samp = pd.concat([df[df.q == q].sample(2, random_state=11) for q in range(5)])

    def clahe_lab(im):
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def global_he(im):
        ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
        ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)

    def auto_gamma(im):
        m = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean() / 255
        gma = np.log(0.5) / np.log(max(min(m, 0.99), 0.01))
        return np.clip(255 * (im / 255.0) ** gma, 0, 255).astype(np.uint8)

    def stretch(im):
        lo, hi = np.percentile(im, (1, 99))
        return np.clip((im.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)

    def ssr(im):  # single-scale retinex on luminance, rescaled
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        L = lab[..., 0].astype(float) + 1
        sig = max(2, min(im.shape[:2]) / 4)
        R = np.log(L) - np.log(cv2.GaussianBlur(L, (0, 0), sig))
        R = (R - R.min()) / (R.max() - R.min() + 1e-9) * 255
        lab[..., 0] = R.astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    ops = [("original", lambda x: x), ("global HE (Y)", global_he), ("CLAHE (L, 2.0, 4x4)", clahe_lab),
           ("auto gamma", auto_gamma), ("1-99% stretch", stretch), ("single-scale retinex", ssr)]
    fig, axes = plt.subplots(len(samp), len(ops), figsize=(len(ops) * 1.6, len(samp) * 1.6))
    for r_i, (_, row) in enumerate(samp.iterrows()):
        im = load_bgr(row.path)
        for c_i, (name, f) in enumerate(ops):
            out = cv2.resize(f(im), (64, 64), interpolation=cv2.INTER_AREA)
            axes[r_i, c_i].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            axes[r_i, c_i].axis("off")
            if r_i == 0:
                axes[r_i, c_i].set_title(name, fontsize=7)
        axes[r_i, 0].text(-4, 32, f"{CLASS_NAMES[row.label]}\nY={row.meanY:.0f}", fontsize=6, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(OUT / "b_preproc_preview.png", dpi=120)
    plt.close(fig)

    # ---- digit legibility at candidate resolutions (SL20 vs SL30, smallest-quartile images)
    small = pd.concat([df[(df.label == l) & (df.min_side <= 32) & (df.n_defects == 0)].sample(3, random_state=5) for l in (0, 1)]
                      + [df[(df.label == l) & (df.min_side.between(40, 60)) & (df.n_defects == 0)].sample(2, random_state=5) for l in (0, 1)])
    sizes = [24, 32, 48, 64, 96]
    fig, axes = plt.subplots(len(small), len(sizes) + 1, figsize=(10, len(small) * 1.5))
    for r_i, (_, row) in enumerate(small.iterrows()):
        im = load_bgr(row.path)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        axes[r_i, 0].imshow(cv2.resize(g, (96, 96), interpolation=cv2.INTER_NEAREST), cmap="gray")
        axes[r_i, 0].set_title(f"native {row.w}x{row.h}", fontsize=6)
        for c_i, s in enumerate(sizes, start=1):
            interp = cv2.INTER_AREA if s < min(g.shape) else cv2.INTER_LINEAR
            axes[r_i, c_i].imshow(cv2.resize(cv2.resize(g, (s, s), interpolation=interp), (96, 96),
                                             interpolation=cv2.INTER_NEAREST), cmap="gray")
            if r_i == 0:
                axes[r_i, c_i].set_title(f"{s}x{s}", fontsize=7)
        for a in axes[r_i]:
            a.axis("off")
    fig.suptitle("SL20/SL30 digit legibility after resizing (rows: 3x SL20 small, 3x SL30 small, 2x SL20 mid, 2x SL30 mid)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "b_resolution_preview.png", dpi=120)
    plt.close(fig)

    df.to_csv(OUT / "per_image_stats_ext.csv", index=False)
    (OUT / "summary_b.md").write_text("\n\n".join(report_sections), encoding="utf-8")
    print("\n\n".join(report_sections))


if __name__ == "__main__":
    main()
