"""
PHASE 1 - Dataset forensic audit.

Computes per-image measurements for EVERY training image and writes:
  analysis/output/phase1/per_image_stats.csv   (one row per image)
  analysis/output/phase1/summary.md            (all summary tables)
  analysis/output/phase1/*.png                 (plots and sample grids)

All thresholds used to label images (dark, bright, low contrast, blurry, ...)
are defined in the THRESHOLDS dict below so they can be reported and defended.
"""
from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Training Set"
OUT = ROOT / "analysis" / "output" / "phase1"
OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {0: "SL20", 1: "SL30", 2: "NoTrucks", 3: "PriorityInt", 4: "GoStraight"}
RNG = np.random.default_rng(42)

# WHAT counts as dark or blurry? We need a rule we can actually explain.
# These are screening thresholds, then we inspect the images.
# Luminance Y is in [0,255], using OpenCV Rec.601 weights.
THRESHOLDS = {
    "dark_meanY": 60,          # mean luminance below this -> "dark"
    "very_dark_meanY": 35,     # severe underexposure
    "bright_meanY": 180,       # mean luminance above this -> "bright"
    "overexp_clip_frac": 0.05, # >5% pixels at Y>=250 -> "overexposed / clipped highlights"
    "low_contrast_rms": 20,    # std(Y) below this -> "low contrast"
    "very_low_contrast_rms": 12,
    "blur_lapvar64": 100,      # var(Laplacian) on 64x64 resize below this -> "blurry"
    "very_blur_lapvar64": 40,
}

# HSV colour masks (OpenCV hue range 0..179).
def color_masks(hsv: np.ndarray) -> dict[str, np.ndarray]:
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return {
        "red": ((h <= 10) | (h >= 160)) & (s >= 70) & (v >= 40),
        "blue": (h >= 95) & (h <= 130) & (s >= 70) & (v >= 35),
        "yellow": (h >= 15) & (h <= 35) & (s >= 80) & (v >= 70),
        "white": (s < 50) & (v >= 140),
        "black": v < 50,
    }


def read_image(path: Path):
    raw = path.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    pil = Image.open(io.BytesIO(raw))
    mode = pil.mode
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    return img, mode, md5, len(raw)


def dhash64(gray: np.ndarray) -> np.uint64:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def immerkaer_noise(gray: np.ndarray) -> float:
    """Fast noise std estimate (Immerkaer 1996). Confounds fine texture with noise."""
    g = gray.astype(np.float64)
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    conv = cv2.filter2D(g, -1, m, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    hh, ww = g.shape
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6 * (ww - 2) * (hh - 2)))


def sign_blob(masks: dict[str, np.ndarray]):
    """Largest coloured (red|blue|yellow) connected component after closing -> approximate sign extent."""
    m = (masks["red"] | masks["blue"] | masks["yellow"]).astype(np.uint8)
    hh, ww = m.shape
    k = max(3, int(round(min(hh, ww) * 0.08)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.nan, np.nan, np.nan
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[i]
    if area < 0.02 * hh * ww:
        return np.nan, np.nan, np.nan
    bbox_frac = (bw * bh) / (hh * ww)
    cx, cy = cents[i]
    offset = np.hypot((cx - ww / 2) / ww, (cy - hh / 2) / hh)
    return bbox_frac, offset, max(bw / ww, bh / hh)


def analyse(path: Path, label: int) -> dict:
    rec = {"path": str(path.relative_to(DATA)), "label": label, "file": path.name}
    parts = path.stem.split("_")
    rec["track"] = f"{label}_{parts[1]}" if len(parts) == 3 else f"{label}_unk"
    rec["frame"] = int(parts[2]) if len(parts) == 3 else -1
    try:
        img, mode, md5, nbytes = read_image(path)
    except Exception as e:  # corrupted file
        rec["readable"] = False
        rec["error"] = repr(e)
        return rec
    if img is None:
        rec["readable"] = False
        return rec
    rec.update(readable=True, pil_mode=mode, md5=md5, bytes=nbytes,
               channels=1 if img.ndim == 2 else img.shape[2], dtype=str(img.dtype))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        rec["alpha_min"] = int(img[..., 3].min())
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    hh, ww = img.shape[:2]
    rec.update(w=ww, h=hh, aspect=ww / hh, pixels=ww * hh, min_side=min(ww, hh))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    y = gray.astype(np.float64)
    rec.update(meanY=y.mean(), medY=np.median(y), stdY=y.std(),
               p5Y=np.percentile(y, 5), p95Y=np.percentile(y, 95),
               clip_hi=(gray >= 250).mean(), clip_lo=(gray <= 5).mean())
    rec["range90"] = rec["p95Y"] - rec["p5Y"]

    # centre (sign interior) vs border strip (mostly background in cropped signs)
    b = max(1, int(round(0.12 * min(hh, ww))))
    centre = gray[hh // 4: 3 * hh // 4, ww // 4: 3 * ww // 4].astype(float)
    border = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(), gray[:, :b].ravel(), gray[:, -b:].ravel()]).astype(float)
    rec.update(centreY=centre.mean(), centre_std=centre.std(), borderY=border.mean())
    sides = [gray[:b].mean(), gray[-b:].mean(), gray[:, :b].mean(), gray[:, -b:].mean()]
    rec["border_side_range"] = float(max(sides) - min(sides))  # background illumination gradient indicator
    rec["edge_row_const"] = float(min(gray[0].std(), gray[-1].std(), gray[:, 0].std(), gray[:, -1].std()))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    rec.update(meanS=hsv[..., 1].mean(), p90S=np.percentile(hsv[..., 1], 90), meanV=hsv[..., 2].mean(),
               meanL=lab[..., 0].mean(), meanA=lab[..., 1].mean() - 128, meanB=lab[..., 2].mean() - 128,
               meanR=img[..., 2].mean(), meanG=img[..., 1].mean(), meanBl=img[..., 0].mean())
    rec["glare_frac"] = float(((hsv[..., 2] >= 240) & (hsv[..., 1] < 30)).mean())

    masks = color_masks(hsv)
    cm = np.zeros((hh, ww), bool)
    cm[hh // 4: 3 * hh // 4, ww // 4: 3 * ww // 4] = True
    for k, m in masks.items():
        rec[f"frac_{k}"] = m.mean()
        rec[f"cfrac_{k}"] = m[cm].mean()  # inside central box
    rec["blob_bbox_frac"], rec["blob_offset"], rec["blob_extent"] = sign_blob(masks)

    # quality: sharpness measured at native size AND at a fixed 64x64 size (comparable across sizes)
    rec["lapvar_native"] = cv2.Laplacian(gray, cv2.CV_64F).var()
    g64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    rec["lapvar64"] = cv2.Laplacian(g64, cv2.CV_64F).var()
    gx = cv2.Sobel(g64, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g64, cv2.CV_64F, 0, 1, ksize=3)
    rec["tenengrad64"] = float((gx ** 2 + gy ** 2).mean())
    ex, ey = (gx ** 2).sum(), (gy ** 2).sum()
    rec["grad_anisotropy"] = float(abs(ex - ey) / (ex + ey + 1e-9))  # motion-blur indicator
    f = np.fft.fftshift(np.abs(np.fft.fft2(g64 - g64.mean())) ** 2)
    yy, xx = np.mgrid[-32:32, -32:32]
    r = np.hypot(yy, xx)
    rec["hf_ratio64"] = float(f[r > 16].sum() / (f.sum() + 1e-9))
    med = np.median(g64)
    edges = cv2.Canny(g64, int(max(0, 0.66 * med)), int(min(255, 1.33 * med) + 1))
    rec["edge_density64"] = float((edges > 0).mean())
    rec["noise_sigma"] = immerkaer_noise(gray)
    rec["dhash"] = dhash64(gray)
    return rec


def collect() -> pd.DataFrame:
    rows = []
    t0 = time.time()
    for cdir in sorted(DATA.iterdir(), key=lambda p: p.name):
        if not cdir.is_dir():
            continue
        label = int(cdir.name)
        for p in sorted(cdir.iterdir()):
            if p.is_file():
                rows.append(analyse(p, label))
    df = pd.DataFrame(rows)
    print(f"analysed {len(df)} files in {time.time() - t0:.1f}s")
    return df


# ------------------------------------------------------------------ helpers for reporting
def load_bgr(rel: str) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(DATA / rel), np.uint8), cv2.IMREAD_COLOR)


def grid(df_sel: pd.DataFrame, fname: str, title: str, cols: int = 10, cell: int = 72, extra: str | None = None):
    n = len(df_sel)
    if n == 0:
        return
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.45 + 0.4))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), df_sel.iterrows()):
        im = cv2.cvtColor(load_bgr(r["path"]), cv2.COLOR_BGR2RGB)
        ax.imshow(cv2.resize(im, (cell, cell), interpolation=cv2.INTER_NEAREST))
        lab = f"{r['label']}:{CLASS_NAMES[r['label']]}\n{r['w']}x{r['h']}"
        if extra:
            lab += f" {extra}={r[extra]:.0f}" if abs(r[extra]) >= 10 else f" {extra}={r[extra]:.2f}"
        ax.set_title(lab, fontsize=6)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=110)
    plt.close(fig)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        vals = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row.values]
        out.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(out)


def main():
    df = collect()
    df.drop(columns=["dhash"]).to_csv(OUT / "per_image_stats.csv", index=False)
    report_sections: list[str] = ["# Phase 1 audit - summary\n", "## Thresholds\n", str(THRESHOLDS), ""]

    # ---------------- 1.1 structure
    report_sections.append("## 1.1 Structure")
    report_sections.append(f"Total files: {len(df)}; unreadable: {(~df.readable).sum()}")
    report_sections.append(f"PIL modes: {df.pil_mode.value_counts().to_dict()}; channels: {df.channels.value_counts().to_dict()}; dtypes: {df.dtype.value_counts().to_dict()}")
    if "alpha_min" in df:
        report_sections.append(f"Images with alpha channel: {df.alpha_min.notna().sum()}, of which alpha not fully opaque: {(df.alpha_min < 255).sum()}")
    per = df.groupby("label").agg(images=("file", "size"), tracks=("track", "nunique"))
    per["frames_per_track_min"] = df.groupby(["label", "track"]).size().groupby("label").min()
    per["frames_per_track_max"] = df.groupby(["label", "track"]).size().groupby("label").max()
    per["pct_of_data"] = 100 * per.images / per.images.sum()
    per["imbalance_vs_max"] = per.images.max() / per.images
    per.index = [f"{i} {CLASS_NAMES[i]}" for i in per.index]
    per.index.name = "class"
    report_sections.append(md_table(per))
    report_sections.append(f"Filename pattern check: all names have 3 underscore-separated fields: {(df.frame >= 0).all()}")
    track_sizes = df.groupby("track").size()
    report_sections.append(f"Track size distribution: {track_sizes.value_counts().to_dict()}")

    # exact duplicates
    dup = df[df.duplicated("md5", keep=False)]
    report_sections.append(f"Exact duplicate files (md5): {len(dup)} files in {dup.md5.nunique()} groups; "
             f"cross-class exact duplicates: {(dup.groupby('md5').label.nunique() > 1).sum()}")

    # near duplicates via dHash (64-bit) - all pairs
    hashes = df.dhash.values.astype(np.uint64)
    tracks = df.track.values
    labels = df.label.values
    n = len(hashes)
    near_same_track = near_cross_track_same_cls = near_cross_cls = 0
    cross_examples = []
    for i0 in range(0, n, 500):
        blk = hashes[i0:i0 + 500, None] ^ hashes[None, :]
        d = np.bitwise_count(blk)
        ii, jj = np.nonzero(d <= 3)
        ii = ii + i0
        keep = jj > ii
        ii, jj = ii[keep], jj[keep]
        st = tracks[ii] == tracks[jj]
        sc = labels[ii] == labels[jj]
        near_same_track += int(st.sum())
        near_cross_track_same_cls += int((~st & sc).sum())
        near_cross_cls += int((~sc).sum())
        for a, b2 in zip(ii[~st], jj[~st]):
            if len(cross_examples) < 2000:
                cross_examples.append((a, b2))
    report_sections.append(f"Near-duplicate pairs (dHash Hamming<=3): same track={near_same_track}, "
             f"different track same class={near_cross_track_same_cls}, different class={near_cross_cls}")
    if cross_examples:
        ce = pd.DataFrame(cross_examples, columns=["a", "b"])
        ce["ta"], ce["tb"] = tracks[ce.a], tracks[ce.b]
        report_sections.append(f"Distinct track pairs linked by cross-track near-dups: {ce[['ta','tb']].drop_duplicates().shape[0]}")
        sel = ce.drop_duplicates(["ta", "tb"]).head(12)
        pairs = pd.concat([df.iloc[sel.a.values], df.iloc[sel.b.values]]).reset_index(drop=True)
        order = np.ravel(np.column_stack([np.arange(len(sel)), np.arange(len(sel)) + len(sel)]))
        grid(pairs.iloc[order], "grid_cross_track_neardups.png", "Cross-track near-duplicate pairs (side by side)", cols=8)

    # one complete track to illustrate sequence structure
    t_ex = df[df.label == 1].track.unique()[3]
    grid(df[df.track == t_ex].sort_values("frame"), "grid_one_track.png", f"All frames of track {t_ex}", cols=10, extra="w")

    # ---------------- 1.2 geometry
    report_sections.append("\n## 1.2 Resolution & geometry")
    report_sections.append(md_table(df[["w", "h", "aspect", "pixels", "min_side"]].describe(percentiles=[.05, .25, .5, .75, .95]).T))
    res_freq = df.groupby(["w", "h"]).size().sort_values(ascending=False).head(15).rename("count").to_frame()
    res_freq.index = [f"{a}x{b}" for a, b in res_freq.index]
    res_freq.index.name = "WxH"
    report_sections.append("Top-15 exact resolutions:\n" + md_table(res_freq, "{:.0f}"))
    report_sections.append(f"Distinct resolutions: {df.groupby(['w','h']).ngroups}; square images: {(df.w == df.h).mean()*100:.1f}%; "
             f"|aspect-1|>0.1: {(abs(df.aspect-1) > 0.1).mean()*100:.1f}%")
    bins = [0, 32, 48, 64, 96, 128, 10_000]
    ms = pd.cut(df.min_side, bins, right=False).value_counts(sort=False)
    report_sections.append("min(side) bins (count, %): " + ", ".join(f"{k}: {v} ({100*v/len(df):.1f}%)" for k, v in ms.items()))
    g = df.groupby("label")
    geo = g[["w", "h", "aspect", "min_side"]].median()
    geo["min_side_p5"] = g.min_side.quantile(.05)
    geo["min_side_p95"] = g.min_side.quantile(.95)
    geo["pct_lt_32"] = g.min_side.apply(lambda s: 100 * (s < 32).mean())
    geo["blob_found_pct"] = g.blob_bbox_frac.apply(lambda s: 100 * s.notna().mean())
    geo["blob_bbox_frac_med"] = g.blob_bbox_frac.median()
    geo["blob_extent_med"] = g.blob_extent.median()
    geo["blob_offset_med"] = g.blob_offset.median()
    geo["blob_offset_p95"] = g.blob_offset.quantile(.95)
    geo.index = [f"{i} {CLASS_NAMES[i]}" for i in geo.index]
    geo.index.name = "class"
    report_sections.append("Per class geometry (blob = largest red/blue/yellow component, approximate sign extent):\n" + md_table(geo))
    report_sections.append(f"Images whose outermost row/col is constant (std<1, possible padding): {(df.edge_row_const < 1).sum()}")
    fr = df.groupby("frame").min_side.median()
    report_sections.append(f"Median min_side by frame index (frame 0,10,20,29): {fr.get(0)}, {fr.get(10)}, {fr.get(20)}, {fr.get(29)}")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for lab in range(5):
        s = df[df.label == lab]
        ax[0, 0].hist(s.w, bins=np.arange(20, 260, 5), alpha=.5, label=CLASS_NAMES[lab], density=True)
        ax[0, 1].hist(s.aspect, bins=np.linspace(.7, 1.4, 50), alpha=.5, label=CLASS_NAMES[lab], density=True)
        ax[1, 0].scatter(s.w, s.h, s=3, alpha=.4, label=CLASS_NAMES[lab])
    ax[0, 0].set(title="Width distribution (density)", xlabel="width px")
    ax[0, 1].set(title="Aspect ratio w/h", xlabel="w/h")
    ax[1, 0].set(title="Width vs height", xlabel="w", ylabel="h")
    ax[1, 1].boxplot([df[df.label == l].min_side for l in range(5)], tick_labels=[CLASS_NAMES[l] for l in range(5)])
    ax[1, 1].set(title="min(side) per class", ylabel="px")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_geometry.png", dpi=110)
    plt.close(fig)

    # ---------------- 1.3 illumination
    report_sections.append("\n## 1.3 Illumination")
    T = THRESHOLDS
    df["is_dark"] = df.meanY < T["dark_meanY"]
    df["is_very_dark"] = df.meanY < T["very_dark_meanY"]
    df["is_bright"] = df.meanY > T["bright_meanY"]
    df["is_overexp"] = df.clip_hi > T["overexp_clip_frac"]
    df["is_lowcon"] = df.stdY < T["low_contrast_rms"]
    df["is_very_lowcon"] = df.stdY < T["very_low_contrast_rms"]
    df["is_blur"] = df.lapvar64 < T["blur_lapvar64"]
    df["is_very_blur"] = df.lapvar64 < T["very_blur_lapvar64"]
    flags = ["is_dark", "is_very_dark", "is_bright", "is_overexp", "is_lowcon", "is_very_lowcon", "is_blur", "is_very_blur"]
    report_sections.append(md_table(df[["meanY", "medY", "stdY", "range90", "clip_hi", "clip_lo", "meanS", "p90S", "glare_frac",
                          "border_side_range", "centreY", "borderY"]].describe(percentiles=[.05, .25, .5, .75, .95]).T))
    fl = df.groupby("label")[flags].mean() * 100
    fl.loc["ALL"] = df[flags].mean() * 100
    fl.index = [f"{i} {CLASS_NAMES[i]}" if i != "ALL" else "ALL" for i in fl.index]
    fl.index.name = "class (% of images)"
    report_sections.append(md_table(fl, "{:.1f}"))
    report_sections.append(f"Dark AND low-contrast: {(df.is_dark & df.is_lowcon).mean()*100:.1f}%; "
             f"dark images that are also blurry: {(df.is_dark & df.is_blur).sum()} / {df.is_dark.sum()}")
    ill = g[["meanY", "stdY", "range90", "meanS", "p90S", "clip_hi", "glare_frac", "centreY", "borderY"]].median()
    ill.index = [f"{i} {CLASS_NAMES[i]}" for i in ill.index]
    ill.index.name = "class (median)"
    report_sections.append(md_table(ill))
    # within-track vs between-track variance of brightness (are conditions per sequence?)
    tm = df.groupby("track").meanY.transform("mean")
    report_sections.append(f"Brightness variance explained by track (R^2 of track means): "
             f"{1 - ((df.meanY - tm) ** 2).sum() / ((df.meanY - df.meanY.mean()) ** 2).sum():.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(df.meanY, bins=60, color="gray")
    ax[0].axvline(T["dark_meanY"], c="b", ls="--")
    ax[0].axvline(T["bright_meanY"], c="r", ls="--")
    ax[0].set(title="Mean luminance (all images)", xlabel="mean Y")
    ax[1].hist(df.stdY, bins=60, color="gray")
    ax[1].axvline(T["low_contrast_rms"], c="b", ls="--")
    ax[1].set(title="RMS contrast = std(Y)", xlabel="std Y")
    allhist = np.zeros(256)
    for rel in df.sample(1500, random_state=0).path:
        allhist += np.bincount(cv2.cvtColor(load_bgr(rel), cv2.COLOR_BGR2GRAY).ravel(), minlength=256)
    ax[2].bar(np.arange(256), allhist / allhist.sum(), width=1, color="k")
    ax[2].set(title="Pooled intensity histogram (1500 random images)", xlabel="Y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_illumination.png", dpi=110)
    plt.close(fig)

    metrics = [("min_side", "min side px"), ("meanY", "mean Y"), ("stdY", "std Y"), ("meanS", "mean saturation"),
               ("lapvar64", "var Laplacian @64"), ("noise_sigma", "noise sigma"), ("hf_ratio64", "HF energy ratio"),
               ("edge_density64", "edge density"), ("glare_frac", "glare frac")]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for a, (m, t) in zip(axes.ravel(), metrics):
        a.boxplot([df[df.label == l][m] for l in range(5)], tick_labels=[CLASS_NAMES[l] for l in range(5)], showfliers=False)
        a.set_title(t, fontsize=9)
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_perclass_box.png", dpi=110)
    plt.close(fig)

    # ---------------- 1.4 quality
    report_sections.append("\n## 1.4 Blur / noise / quality")
    report_sections.append(md_table(df[["lapvar_native", "lapvar64", "tenengrad64", "hf_ratio64", "edge_density64",
                          "noise_sigma", "grad_anisotropy"]].describe(percentiles=[.05, .25, .5, .75, .95]).T))
    q = g[["lapvar64", "hf_ratio64", "edge_density64", "noise_sigma", "grad_anisotropy"]].median()
    q.index = [f"{i} {CLASS_NAMES[i]}" for i in q.index]
    q.index.name = "class (median)"
    report_sections.append(md_table(q))
    report_sections.append("Spearman correlations: " + ", ".join(
        f"{a}~{b}={df[a].corr(df[b], method='spearman'):.2f}" for a, b in
        [("lapvar64", "min_side"), ("lapvar64", "stdY"), ("lapvar64", "meanY"), ("noise_sigma", "stdY"),
         ("lapvar64", "frame"), ("min_side", "frame"), ("hf_ratio64", "lapvar64")]))

    # ---------------- 1.5 colour
    report_sections.append("\n## 1.5 Colour")
    cf = g[[c for c in df.columns if c.startswith("frac_") or c.startswith("cfrac_")]].mean() * 100
    cf.index = [f"{i} {CLASS_NAMES[i]}" for i in cf.index]
    cf.index.name = "class (mean % pixels)"
    report_sections.append(md_table(cf, "{:.1f}"))
    lab_stats = g[["meanL", "meanA", "meanB", "meanR", "meanG", "meanBl"]].agg(["mean", "std"])
    lab_stats.columns = [f"{a}_{b}" for a, b in lab_stats.columns]
    lab_stats.index = [f"{i} {CLASS_NAMES[i]}" for i in lab_stats.index]
    lab_stats.index.name = "class"
    report_sections.append(md_table(lab_stats))
    for lab, colname in [(0, "frac_red"), (1, "frac_red"), (2, "frac_red"), (3, "frac_red"), (4, "frac_blue")]:
        s = df[df.label == lab][colname]
        report_sections.append(f"class {lab}: images with <2% {colname[5:]} pixels (colour faded/dark): {(s < .02).mean()*100:.1f}%")

    # per-class hue histogram of saturated pixels + mean/std images
    fig, axes = plt.subplots(3, 5, figsize=(16, 9))
    for lab in range(5):
        hues = np.zeros(180)
        acc = np.zeros((48, 48, 3))
        acc2 = np.zeros((48, 48, 3))
        sub = df[df.label == lab].sample(min(600, (df.label == lab).sum()), random_state=1)
        for rel in sub.path:
            im = load_bgr(rel)
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            sel = (hsv[..., 1] > 70) & (hsv[..., 2] > 40)
            hues += np.bincount(hsv[..., 0][sel], minlength=180)[:180]
            r = cv2.resize(im, (48, 48), interpolation=cv2.INTER_AREA).astype(float)
            acc += r
            acc2 += r ** 2
        mean = acc / len(sub)
        std = np.sqrt(np.maximum(acc2 / len(sub) - mean ** 2, 0))
        axes[0, lab].bar(np.arange(180), hues / max(hues.sum(), 1), width=1,
                         color=[plt.cm.hsv(h / 180) for h in range(180)])
        axes[0, lab].set_title(f"{lab} {CLASS_NAMES[lab]}: hue of saturated px", fontsize=8)
        axes[1, lab].imshow(cv2.cvtColor(mean.astype(np.uint8), cv2.COLOR_BGR2RGB))
        axes[1, lab].set_title("mean image", fontsize=8)
        mn = mean.mean(2)
        axes[2, lab].imshow(std.mean(2), cmap="magma")
        axes[2, lab].set_title("pixel std", fontsize=8)
        axes[1, lab].axis("off")
        axes[2, lab].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_color_mean_images.png", dpi=110)
    plt.close(fig)

    # ---------------- sample grids
    rnd = pd.concat([df[df.label == l].sample(10, random_state=7) for l in range(5)])
    grid(rnd, "grid_random_per_class.png", "10 random samples per class (rows = class)", cols=10)
    grid(df.nsmallest(20, "meanY"), "grid_darkest.png", "Darkest 20 (mean Y)", extra="meanY")
    grid(df.nlargest(20, "meanY"), "grid_brightest.png", "Brightest 20 (mean Y)", extra="meanY")
    grid(df.nsmallest(20, "stdY"), "grid_lowcontrast.png", "Lowest RMS contrast 20", extra="stdY")
    grid(df.nsmallest(20, "lapvar64"), "grid_blurriest.png", "Lowest var(Laplacian)@64 (blurriest) 20", extra="lapvar64")
    grid(df.nsmallest(20, "pixels"), "grid_smallest.png", "Smallest 20 images", extra="pixels")
    grid(df.nlargest(10, "pixels"), "grid_largest.png", "Largest 10 images", extra="pixels")
    grid(df.nlargest(20, "glare_frac"), "grid_glare.png", "Most glare (V>=240,S<30) 20", extra="glare_frac")
    grid(df.nlargest(20, "blob_offset").dropna(subset=["blob_offset"]), "grid_offcentre.png",
         "Largest colour-blob offset from centre (off-centre / clutter) 20", extra="blob_offset")
    grid(df.nlargest(20, "border_side_range"), "grid_uneven.png", "Largest border-side luminance range (uneven light) 20",
         extra="border_side_range")
    grid(df.nlargest(20, "grad_anisotropy"), "grid_anisotropic.png", "Most anisotropic gradients (motion-blur candidates) 20",
         extra="grad_anisotropy")
    # random sample from quantiles of brightness to show representativeness
    df["meanY_q"] = pd.qcut(df.meanY, 10, labels=False)
    grid(pd.concat([df[df.meanY_q == q].sample(5, random_state=3) for q in range(10)]),
         "grid_brightness_deciles.png", "5 random images from each brightness decile (darkest -> brightest)", cols=10, extra="meanY")

    # ---------------- 1.6 class separability preview (leave-one-TRACK-out kNN
    # NOT a final experiment)
    report_sections.append("\n## 1.6 Separability preview: 5-NN with all same-track neighbours excluded")
    feats_hog, feats_col = [], []
    for rel in df.path:
        im = load_bgr(rel)
        g32 = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
        feats_hog.append(hog(g32, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2-Hys"))
        hsv = cv2.cvtColor(cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        hst = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel()
        feats_col.append(np.sqrt(hst / hst.sum()))
    results = {}
    for name, X in [("HOG32 (gray shape)", np.array(feats_hog)), ("HSV hist (colour only)", np.array(feats_col))]:
        nn = NearestNeighbors(n_neighbors=120).fit(X)
        _, idx = nn.kneighbors(X)
        pred, consensus = [], []
        for i in range(len(df)):
            cand = [j for j in idx[i] if tracks[j] != tracks[i]][:5]
            votes = np.bincount(labels[cand], minlength=5) if cand else np.zeros(5, int)
            pred.append(int(votes.argmax()))
            consensus.append(votes.max() if cand else 0)
        pred = np.array(pred)
        cmx = confusion_matrix(labels, pred, labels=range(5))
        acc = (pred == labels).mean()
        results[name] = (pred, np.array(consensus))
        cmd = pd.DataFrame(cmx, index=[f"T{l} {CLASS_NAMES[l]}" for l in range(5)], columns=[f"P{l}" for l in range(5)])
        cmd.index.name = name
        report_sections.append(f"**{name}** accuracy={acc:.3f}\n" + md_table(cmd, "{:.0f}"))
    pred_h, cons_h = results["HOG32 (gray shape)"]
    df["knn_hog_pred"] = pred_h
    df["knn_hog_wrong_unanimous"] = (pred_h != labels) & (cons_h == 5)
    sus = df[df.knn_hog_wrong_unanimous]
    report_sections.append(f"Images where all 5 cross-track HOG neighbours disagree with label (mislabel/hard candidates): {len(sus)}; "
             f"by class {sus.label.value_counts().sort_index().to_dict()}; tracks involved: {sus.track.nunique()}")
    grid(sus.sample(min(30, len(sus)), random_state=0) if len(sus) else sus, "grid_suspicious.png",
         "Cross-track 5-NN (HOG) unanimously disagrees with label - title shows TRUE label", extra="knn_hog_pred")
    wrong = df[(pred_h != labels)]
    report_sections.append("Error rate of HOG-kNN preview vs. quality flags: " + ", ".join(
        f"{f}: {100*(df[df[f]].knn_hog_pred != df[df[f]].label).mean():.1f}% (n={df[f].sum()})" for f in
        ["is_dark", "is_lowcon", "is_blur", "is_overexp"] if df[f].sum() > 0) +
        f"; overall {100*len(wrong)/len(df):.1f}%; images with min_side<32: "
        f"{100*(df[df.min_side < 32].knn_hog_pred != df[df.min_side < 32].label).mean():.1f}%")

    df.drop(columns=["dhash"]).to_csv(OUT / "per_image_stats.csv", index=False)
    (OUT / "summary.md").write_text("\n\n".join(report_sections), encoding="utf-8")
    print("\n\n".join(report_sections))


if __name__ == "__main__":
    main()
