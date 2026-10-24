# Phase 1 audit - summary

This file is the detailed numerical record of the first inspection of all 6,960 training images. It checks class balance, repeated views of the same sign, image sizes, lighting, color, and early classification previews. Use it to look up the measurements behind the conclusions. For an explanation of what they mean, start with the [dataset audit](../../reports/phase1_dataset_audit.md).

**How to read the tables:** a class is a sign category; a track is 30 views of the same physical sign. `ALL` combines all classes. `50%` is the median (middle value); `5%` is the value at or below which 5% of images fall. A fraction such as 0.05 means 5%, but tables explicitly labeled as percentages already use a 0-100 scale. `std` is standard deviation, a measure of spread. In confusion matrices, `T` marks the true class, `P` marks the predicted class, and diagonal entries are correct predictions.

**Interpretation limits:** the early `is_blur` and `is_very_blur` rules were later found to confuse darkness with blur. Near-duplicate counts are automatically detected candidates; the audit judged the cross-class matches to be false matches. The 5-NN classification scores are preliminary checks, not final validation results.

## Class labels

| Label | Name | Sign |
| --- | --- | --- |
| 0 | SL20 | Speed limit 20 |
| 1 | SL30 | Speed limit 30 |
| 2 | NoTrucks | No overtaking by trucks (short name in the analysis) |
| 3 | PriorityInt | Right of way at the next intersection |
| 4 | GoStraight | Go straight |

## Common column names

| Name | Meaning |
| --- | --- |
| `w`, `h`, `aspect`, `min_side` | Width, height, width/height ratio, and shorter side in pixels. |
| `meanY`, `medY`, `stdY` | Mean, median, and spread of grayscale brightness (0-255). |
| `range90` | Difference between the 95th and 5th brightness percentiles. |
| `meanS`, `p90S` | Mean and 90th-percentile color saturation (0-255). |
| `clip_hi`, `clip_lo`, `glare_frac` | Fractions of pixels near white, near black, or matching a bright low-saturation glare rule. |
| `centreY`, `borderY`, `border_side_range` | Brightness in center and border regions, and the spread between border-side averages. |
| `lapvar_native`, `lapvar64`, `tenengrad64` | Edge-based sharpness proxies at original size or after resizing to 64 by 64. |
| `hf_ratio64`, `edge_density64`, `grad_anisotropy` | Measures of fine detail, the fraction of edge pixels, and the preferred gradient direction. |
| `noise_sigma` | Noise estimate that also responds to texture and contrast. |
| `frac_*`, `cfrac_*` | Detected color-pixel shares in the whole crop and center region; the color table shows percentages. |
| `blob_*` | Properties of the largest detected color region, used as an approximate sign location. |
| `meanL`, `meanA`, `meanB`, `meanR`, `meanG`, `meanBl` | Image-average LAB channels and RGB red, green, blue; suffixes `_mean` and `_std` summarize variation across images. |
| `HOG32`, `HSV hist`, `5-NN` | Shape features at 32 by 32; a color histogram; prediction using five nearest examples. |
| Spearman correlation | Association between ranked measurements, from -1 to 1; does not prove cause. |

## Thresholds

| Setting | Value | Meaning |
| --- | --- | --- |
| `dark_meanY` | 60 | Mean brightness below this is dark. |
| `very_dark_meanY` | 35 | Mean brightness below this is very dark. |
| `bright_meanY` | 180 | Mean brightness above this is bright. |
| `overexp_clip_frac` | 0.05 | Fraction of near-white pixels above this flags clipped highlights. |
| `low_contrast_rms` | 20 | Brightness spread below this is low contrast. |
| `very_low_contrast_rms` | 12 | Brightness spread below this is very low contrast. |
| `blur_lapvar64` | 100 | Early raw sharpness cutoff; unreliable as a blur diagnosis. |
| `very_blur_lapvar64` | 40 | Early raw sharpness cutoff; unreliable as a blur diagnosis. |

## 1.1 Structure

Total files: 6960; unreadable: 0

PIL modes: {'RGB': 6960}; channels: {3: 6960}; dtypes: {'uint8': 6960}

| class | images | tracks | frames_per_track_min | frames_per_track_max | pct_of_data | imbalance_vs_max |
|---|---|---|---|---|---|---|
| 0 SL20 | 210.00 | 7.00 | 30.00 | 30.00 | 3.02 | 10.57 |
| 1 SL30 | 2220.00 | 74.00 | 30.00 | 30.00 | 31.90 | 1.00 |
| 2 NoTrucks | 2010.00 | 67.00 | 30.00 | 30.00 | 28.88 | 1.10 |
| 3 PriorityInt | 1320.00 | 44.00 | 30.00 | 30.00 | 18.97 | 1.68 |
| 4 GoStraight | 1200.00 | 40.00 | 30.00 | 30.00 | 17.24 | 1.85 |

Filename pattern check: all names have 3 underscore-separated fields: True

Track size distribution: {30: 232}

Exact duplicate files (md5): 0 files in 0 groups; cross-class exact duplicates: 0

Near-duplicate pairs (dHash Hamming<=3): same track=120, different track same class=115, different class=23

Distinct track pairs linked by cross-track near-dups: 109

## 1.2 Resolution & geometry

|  | count | mean | std | min | 5% | 25% | 50% | 75% | 95% | max |
|---|---|---|---|---|---|---|---|---|---|---|
| w | 6960.00 | 50.91 | 23.53 | 25.00 | 29.00 | 35.00 | 44.00 | 58.00 | 100.00 | 216.00 |
| h | 6960.00 | 50.42 | 22.32 | 25.00 | 29.00 | 35.00 | 44.00 | 58.00 | 97.00 | 203.00 |
| aspect | 6960.00 | 1.01 | 0.06 | 0.62 | 0.93 | 0.97 | 1.00 | 1.03 | 1.12 | 1.36 |
| pixels | 6960.00 | 3084.90 | 3444.63 | 625.00 | 812.00 | 1225.00 | 1892.00 | 3410.00 | 9800.00 | 43848.00 |
| min_side | 6960.00 | 49.49 | 22.02 | 25.00 | 28.00 | 34.00 | 43.00 | 57.00 | 96.00 | 203.00 |

Top-15 exact resolutions:

| WxH | count |
|---|---|
| 37x37 | 73 |
| 33x34 | 72 |
| 36x36 | 72 |
| 35x35 | 71 |
| 31x31 | 69 |
| 30x30 | 68 |
| 38x38 | 65 |
| 34x34 | 64 |
| 39x39 | 61 |
| 32x33 | 60 |
| 32x32 | 60 |
| 40x40 | 60 |
| 38x39 | 58 |
| 34x35 | 55 |
| 29x29 | 54 |

Distinct resolutions: 1291; square images: 23.2%; |aspect-1|>0.1: 11.9%

min(side) bins (count, %): [0, 32): 1083 (15.6%), [32, 48): 3092 (44.4%), [48, 64): 1540 (22.1%), [64, 96): 884 (12.7%), [96, 128): 280 (4.0%), [128, 10000): 81 (1.2%)

Per class geometry (blob = largest red/blue/yellow component, approximate sign extent):

| class | w | h | aspect | min_side | min_side_p5 | min_side_p95 | pct_lt_32 | blob_found_pct | blob_bbox_frac_med | blob_extent_med | blob_offset_med | blob_offset_p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 SL20 | 45.50 | 45.00 | 0.99 | 45.00 | 28.45 | 97.55 | 16.67 | 94.29 | 0.82 | 0.95 | 0.10 | 0.33 |
| 1 SL30 | 47.00 | 48.00 | 1.00 | 46.00 | 29.00 | 98.00 | 10.95 | 90.00 | 0.68 | 0.88 | 0.08 | 0.33 |
| 2 NoTrucks | 39.00 | 39.00 | 1.00 | 38.00 | 28.00 | 71.00 | 21.44 | 60.50 | 0.41 | 0.70 | 0.14 | 0.48 |
| 3 PriorityInt | 54.00 | 51.00 | 1.08 | 51.00 | 29.00 | 120.00 | 10.76 | 88.11 | 0.70 | 0.90 | 0.13 | 0.39 |
| 4 GoStraight | 40.00 | 41.00 | 0.99 | 40.00 | 28.00 | 84.00 | 19.33 | 93.25 | 0.73 | 0.92 | 0.06 | 0.28 |

Images whose outermost row/col is constant (std<1, possible padding): 528

Median min_side by frame index (frame 0,10,20,29): 29.5, 36.0, 50.5, 95.5

## 1.3 Illumination

|  | count | mean | std | min | 5% | 25% | 50% | 75% | 95% | max |
|---|---|---|---|---|---|---|---|---|---|---|
| meanY | 6960.00 | 97.03 | 51.01 | 5.81 | 22.82 | 55.75 | 92.35 | 132.03 | 189.68 | 248.72 |
| medY | 6960.00 | 90.03 | 57.80 | 5.00 | 18.00 | 44.00 | 78.00 | 126.00 | 204.00 | 255.00 |
| stdY | 6960.00 | 42.98 | 19.74 | 2.66 | 12.26 | 28.63 | 41.19 | 56.07 | 78.08 | 111.09 |
| range90 | 6960.00 | 130.81 | 55.84 | 9.00 | 39.00 | 89.60 | 127.00 | 174.00 | 226.00 | 251.00 |
| clip_hi | 6960.00 | 0.04 | 0.10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.28 | 0.77 |
| clip_lo | 6960.00 | 0.00 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.64 |
| meanS | 6960.00 | 54.77 | 22.92 | 0.86 | 13.55 | 40.75 | 55.73 | 68.44 | 93.73 | 154.64 |
| p90S | 6960.00 | 117.37 | 46.72 | 2.00 | 31.00 | 90.00 | 118.10 | 149.38 | 193.00 | 229.00 |
| glare_frac | 6960.00 | 0.05 | 0.12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.32 | 0.90 |
| border_side_range | 6960.00 | 51.35 | 37.89 | 0.39 | 6.41 | 21.99 | 42.67 | 72.40 | 123.99 | 229.40 |
| centreY | 6960.00 | 101.64 | 55.98 | 4.27 | 24.20 | 55.41 | 94.93 | 140.25 | 203.27 | 249.69 |
| borderY | 6960.00 | 96.41 | 56.18 | 5.68 | 19.87 | 51.15 | 87.21 | 134.11 | 203.28 | 254.69 |

| class (% of images) | is_dark | is_very_dark | is_bright | is_overexp | is_lowcon | is_very_lowcon | is_blur | is_very_blur |
|---|---|---|---|---|---|---|---|---|
| 0 SL20 | 1.0 | 0.0 | 6.2 | 18.1 | 0.0 | 0.0 | 1.4 | 0.0 |
| 1 SL30 | 13.8 | 2.2 | 8.3 | 23.6 | 4.7 | 1.0 | 4.2 | 0.8 |
| 2 NoTrucks | 58.6 | 33.5 | 3.7 | 5.2 | 28.1 | 13.4 | 31.0 | 11.1 |
| 3 PriorityInt | 23.5 | 6.3 | 4.8 | 15.1 | 5.3 | 2.3 | 4.2 | 1.6 |
| 4 GoStraight | 12.2 | 2.2 | 12.8 | 33.1 | 4.8 | 1.2 | 5.1 | 0.8 |
| ALL | 27.9 | 11.9 | 7.0 | 18.1 | 11.4 | 4.8 | 12.0 | 3.9 |

Dark AND low-contrast: 10.1%; dark images that are also blurry: 575 / 1943

| class (median) | meanY | stdY | range90 | meanS | p90S | clip_hi | glare_frac | centreY | borderY |
|---|---|---|---|---|---|---|---|---|---|
| 0 SL20 | 116.15 | 50.29 | 158.00 | 59.48 | 138.50 | 0.00 | 0.00 | 124.43 | 116.86 |
| 1 SL30 | 110.84 | 46.22 | 145.30 | 53.03 | 120.00 | 0.00 | 0.00 | 119.79 | 101.93 |
| 2 NoTrucks | 50.92 | 28.55 | 89.07 | 54.21 | 102.00 | 0.00 | 0.00 | 56.43 | 44.79 |
| 3 PriorityInt | 88.25 | 45.58 | 146.00 | 54.14 | 116.00 | 0.00 | 0.00 | 92.55 | 86.76 |
| 4 GoStraight | 113.77 | 49.16 | 151.05 | 74.14 | 168.00 | 0.00 | 0.01 | 102.32 | 119.21 |

Brightness variance explained by track (R^2 of track means): 0.576

## 1.4 Blur / noise / quality

|  | count | mean | std | min | 5% | 25% | 50% | 75% | 95% | max |
|---|---|---|---|---|---|---|---|---|---|---|
| lapvar_native | 6960.00 | 2004.38 | 2334.07 | 9.03 | 175.30 | 597.17 | 1193.04 | 2523.14 | 6736.96 | 25345.51 |
| lapvar64 | 6960.00 | 718.59 | 839.60 | 4.40 | 49.31 | 195.88 | 425.20 | 906.36 | 2397.03 | 11089.47 |
| tenengrad64 | 6960.00 | 17153.86 | 16520.86 | 65.28 | 1029.84 | 4915.27 | 12006.95 | 24117.54 | 50908.84 | 124144.07 |
| hf_ratio64 | 6960.00 | 0.03 | 0.02 | 0.00 | 0.01 | 0.02 | 0.03 | 0.04 | 0.06 | 0.28 |
| edge_density64 | 6960.00 | 0.17 | 0.06 | 0.00 | 0.05 | 0.13 | 0.17 | 0.21 | 0.26 | 0.32 |
| noise_sigma | 6960.00 | 4.43 | 2.74 | 0.56 | 1.41 | 2.56 | 3.75 | 5.51 | 9.96 | 24.34 |
| grad_anisotropy | 6960.00 | 0.18 | 0.14 | 0.00 | 0.01 | 0.07 | 0.15 | 0.26 | 0.44 | 0.78 |

| class (median) | lapvar64 | hf_ratio64 | edge_density64 | noise_sigma | grad_anisotropy |
|---|---|---|---|---|---|
| 0 SL20 | 835.43 | 0.03 | 0.19 | 4.58 | 0.10 |
| 1 SL30 | 639.96 | 0.03 | 0.19 | 4.33 | 0.13 |
| 2 NoTrucks | 173.64 | 0.03 | 0.15 | 2.58 | 0.16 |
| 3 PriorityInt | 568.60 | 0.03 | 0.19 | 3.98 | 0.17 |
| 4 GoStraight | 642.40 | 0.03 | 0.16 | 4.80 | 0.17 |

Spearman correlations: lapvar64~min_side=0.31, lapvar64~stdY=0.82, lapvar64~meanY=0.42, noise_sigma~stdY=0.64, lapvar64~frame=0.16, min_side~frame=0.79, hf_ratio64~lapvar64=0.25

## 1.5 Colour

| class (mean % pixels) | frac_red | cfrac_red | frac_blue | cfrac_blue | frac_yellow | cfrac_yellow | frac_white | cfrac_white | frac_black | cfrac_black |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 SL20 | 19.4 | 15.1 | 2.0 | 4.1 | 1.9 | 1.3 | 31.2 | 33.3 | 8.1 | 11.0 |
| 1 SL30 | 16.3 | 14.4 | 3.7 | 5.8 | 1.9 | 0.5 | 27.9 | 35.6 | 15.9 | 12.1 |
| 2 NoTrucks | 7.4 | 12.3 | 3.4 | 3.1 | 0.1 | 0.1 | 13.5 | 15.9 | 48.7 | 39.4 |
| 3 PriorityInt | 11.8 | 18.4 | 5.2 | 4.1 | 3.2 | 1.4 | 19.4 | 22.2 | 26.7 | 24.6 |
| 4 GoStraight | 3.9 | 0.4 | 28.3 | 57.0 | 2.4 | 0.1 | 26.6 | 19.4 | 12.5 | 11.8 |

| class | meanL_mean | meanL_std | meanA_mean | meanA_std | meanB_mean | meanB_std | meanR_mean | meanR_std | meanG_mean | meanG_std | meanBl_mean | meanBl_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 SL20 | 127.80 | 34.26 | 5.77 | 3.26 | 4.73 | 2.73 | 132.54 | 34.20 | 117.90 | 34.35 | 114.71 | 35.48 |
| 1 SL30 | 116.98 | 46.68 | 5.27 | 3.16 | 2.47 | 4.61 | 120.80 | 47.30 | 108.65 | 45.32 | 108.34 | 44.31 |
| 2 NoTrucks | 68.44 | 52.27 | 2.76 | 2.02 | -0.85 | 2.70 | 69.64 | 50.44 | 65.03 | 48.92 | 67.88 | 48.32 |
| 3 PriorityInt | 97.99 | 45.46 | 3.78 | 2.13 | 1.42 | 5.45 | 99.50 | 44.02 | 91.64 | 43.46 | 91.92 | 43.89 |
| 4 GoStraight | 124.28 | 49.79 | 3.23 | 2.78 | -7.93 | 6.68 | 113.26 | 47.33 | 118.54 | 49.30 | 132.66 | 52.24 |

class 0: images with <2% red pixels (colour faded/dark): 5.2%

class 1: images with <2% red pixels (colour faded/dark): 11.5%

class 2: images with <2% red pixels (colour faded/dark): 52.6%

class 3: images with <2% red pixels (colour faded/dark): 18.1%

class 4: images with <2% blue pixels (colour faded/dark): 8.4%

## 1.6 Separability preview: 5-NN with all same-track neighbours excluded

**HOG32 (gray shape)** accuracy=0.903

| HOG32 (gray shape) | P0 | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|
| T0 SL20 | 37 | 168 | 5 | 0 | 0 |
| T1 SL30 | 37 | 2077 | 96 | 10 | 0 |
| T2 NoTrucks | 8 | 156 | 1834 | 9 | 3 |
| T3 PriorityInt | 0 | 9 | 7 | 1303 | 1 |
| T4 GoStraight | 2 | 115 | 35 | 14 | 1034 |

**HSV hist (colour only)** accuracy=0.605

| HSV hist (colour only) | P0 | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|
| T0 SL20 | 3 | 158 | 17 | 32 | 0 |
| T1 SL30 | 103 | 1300 | 387 | 413 | 17 |
| T2 NoTrucks | 14 | 374 | 1415 | 203 | 4 |
| T3 PriorityInt | 49 | 523 | 333 | 408 | 7 |
| T4 GoStraight | 2 | 45 | 37 | 33 | 1083 |

Images where all 5 cross-track HOG neighbours disagree with label (mislabel/hard candidates): 117; by class {0: 80, 1: 7, 2: 11, 3: 2, 4: 17}; tracks involved: 37

Error rate of HOG-kNN preview vs. quality flags: is_dark: 8.1% (n=1943), is_lowcon: 5.7% (n=796), is_blur: 6.7% (n=836), is_overexp: 10.5% (n=1262); overall 9.7%; images with min_side<32: 17.5%
