# Phase 1b - defects & preprocessing previews

This file records the follow-up inspection of artificial-looking image defects: blocky pixels, dark patches, streaks, washout, and weak edges. It also links to examples of image corrections and resizing. Use it to understand what the automatic detectors flagged and why visual inspection is needed.

**How to read it:** the first table gives percentages of images in each class. `ALL` combines all classes. Labels are 0 = SL20, 1 = SL30, 2 = NoTrucks, 3 = PriorityInt, and 4 = GoStraight. An occluder is a patch covering part of the sign; washout is a bright, faded appearance. A flag is a rule-based guess, not a confirmed defect.

**Interpretation limits:** the streak detector's 60.0% overall rate was later rejected as a defect-prevalence estimate because ordinary texture also triggers it. `def_blur_norm` selects the bottom 5% of a sharpness score by definition; it does not prove exactly 5% of images are truly blurred. A frame called `clean` here means only that none of the selected rules fired.

## Detector guide

| Measurement / flag | What it tries to find |
| --- | --- |
| `eq_neigh_frac` / `def_pixelated` | Equal neighboring pixels that can indicate blocky pixelation. |
| `occluder_frac` / `def_occluder` | A large, dark region with little texture that may cover the sign. |
| `streak_count` / `def_streaks` | Small bright components; ordinary background texture can also trigger this. |
| `washout` / `def_washout` | Bright images with weak color saturation. |
| `sharp_norm` / `def_blur_norm` | Edge strength divided by brightness variance; low scores suggest softer detail. |
| `is_dark`, `is_overexp`, `is_lowcon` | Darkness, clipped highlights, and low contrast; see the [thresholds](summary.md). |

## Heuristic defect prevalence

Thresholds: eq_neigh_frac>0.45, occluder_frac>0.06, streak_count>=6, washout>0.62, sharp_norm < 5th percentile

| class (% images, heuristic detectors) | def_pixelated | def_occluder | def_streaks | def_washout | def_blur_norm | is_dark | is_overexp | is_lowcon |
|---|---|---|---|---|---|---|---|---|
| 0 SL20 | 0.0 | 19.0 | 80.5 | 8.1 | 0.0 | 1.0 | 18.1 | 0.0 |
| 1 SL30 | 1.8 | 25.9 | 73.8 | 10.9 | 2.3 | 13.8 | 23.6 | 4.7 |
| 2 NoTrucks | 3.7 | 25.4 | 28.0 | 6.2 | 9.8 | 58.6 | 5.2 | 28.1 |
| 3 PriorityInt | 3.3 | 26.1 | 74.8 | 6.5 | 5.2 | 23.5 | 15.1 | 5.3 |
| 4 GoStraight | 5.4 | 27.8 | 68.0 | 14.8 | 2.8 | 12.2 | 33.1 | 4.8 |
| ALL | 3.2 | 25.9 | 60.0 | 9.3 | 5.0 | 27.9 | 18.1 | 11.4 |

## Number of flags per image

An image can trigger several rules. These counts include the unreliable streak flag.

| Flags triggered | Images |
| --- | --- |
| 0 | 737 |
| 1 | 2535 |
| 2 | 2515 |
| 3 | 1063 |
| 4 | 107 |
| 5 | 3 |

## Sharpness and contrast

The Spearman correlation between normalized sharpness (`sharp_norm`) and contrast (`stdY`) is -0.14. Correlation measures association from -1 to 1. The first audit reports a stronger association between raw sharpness and contrast; normalization reduces that confounding.

## Frames without flags

A track is 30 views of the same physical sign. Fraction of clean (no flag) frames per track: median 0.10, min 0.00, max 0.50

## Near-duplicate candidates

The visual audit judged these cross-class matches to be false matches. Cross-class near-dup pairs: 23; meanY of involved images: median 121.7

## Related previews

- [Dark patches](b_grid_occluder.png), [pixelation](b_grid_pixelated.png), [streak candidates](b_grid_streaks.png), [washout](b_grid_washout.png), and [normalized sharpness](b_grid_blur_normalised.png): examples selected by the detectors.
- [100 random images](b_grid_random100.png): sample used for visual inspection.
- [Correction previews](b_preproc_preview.png) and [resize previews](b_resolution_preview.png): visual comparisons, not measured improvements in model accuracy.
- [Dataset audit](../../reports/phase1_dataset_audit.md): interpretation of these results.
