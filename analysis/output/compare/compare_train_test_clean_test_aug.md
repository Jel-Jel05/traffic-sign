# Training, filtered test, and augmented test comparison

This file compares image measurements across the datasets. Use it to see whether new images differ from training in brightness, contrast, size, or defect indicators, and how artificial modifications change them.

**How to read it:** compare rows with the same class. `ALL` combines every class. The first table reports the percentage of images flagged by each rule. The second reports medians (middle values). The final table reports brightness percentiles: 0.05 is the value at or below which 5% of images fall, and 0.50 is the median. These are image measurements, not model accuracy scores.

**Dataset names:** `train` is the supplied training set; `test_clean` is the five-class filtered test subset. The name `test_clean` does not guarantee defect-free images. `test_aug` contains modified versions of the same filtered images. These test sets are paired examples, not independent evidence.

## Dataset sizes

| Dataset | Images |
| --- | --- |
| test_aug | 2250 |
| test_clean | 2250 |
| train | 6960 |

## Class labels

| Class | Name | Sign |
| --- | --- | --- |
| 0 | SL20 | Speed limit 20 |
| 1 | SL30 | Speed limit 30 |
| 2 | NoTrucks | No overtaking by trucks (shortened in these files) |
| 3 | PriorityInt | Right of way at the next intersection |
| 4 | GoStraight | Go straight |

## Column guide

| Column | Meaning |
| --- | --- |
| `meanY` | Average grayscale brightness: 0 is black and 255 is white. |
| `stdY` | Spread of brightness within an image; a rough measure of contrast. |
| `meanS` | Average color saturation (0-255); higher means stronger color. |
| `sharp_norm` | Edge strength divided by brightness variance. Low suggests softer detail; this is a proxy. |
| `noise_sigma` | Estimated noise strength; texture and edges can also raise it. |
| `chroma_noise` | Color variation removed by a small median filter; texture can contribute. |
| `min_side` | Shorter image dimension in pixels. |
| `is_dark` / `is_very_dark` | Average brightness below 60 / 35. |
| `is_bright` | Average brightness above 180. |
| `is_overexp` | More than 5% of pixels have grayscale brightness at least 250. |
| `is_lowcon` | Brightness standard deviation below 20. |
| `def_occluder` | A rule found a dark, nearly uniform region covering more than 6% of the image. |
| `def_pixelated` | More than 45% equal neighboring pixels, averaged over two directions; a rule for blockiness. |
| `const_edge` | An outermost row or column is nearly constant, which may indicate padding. |
| `glare_gt10` | More than 10% of pixels match the bright, low-saturation glare rule. |

## Flag prevalence (% images)

| Class | Dataset | `is_dark` | `is_very_dark` | `is_bright` | `is_overexp` | `is_lowcon` | `def_occluder` | `def_pixelated` | `const_edge` | `glare_gt10` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | test_aug | 15.00 | 0.00 | 0.00 | 11.67 | 1.67 | 31.67 | 1.67 | 0.00 | 13.33 |
| 0 | test_clean | 15.00 | 0.00 | 0.00 | 10.00 | 0.00 | 21.67 | 0.00 | 0.00 | 11.67 |
| 0 | train | 0.95 | 0.00 | 6.19 | 18.10 | 0.00 | 19.05 | 0.00 | 5.24 | 18.57 |
| 1 | test_aug | 14.58 | 3.75 | 4.44 | 39.86 | 6.11 | 30.14 | 7.36 | 2.50 | 37.08 |
| 1 | test_clean | 14.44 | 4.72 | 4.72 | 41.53 | 8.47 | 28.19 | 0.56 | 3.06 | 38.33 |
| 1 | train | 13.83 | 2.16 | 8.29 | 23.56 | 4.68 | 25.95 | 1.76 | 4.14 | 23.11 |
| 2 | test_aug | 56.21 | 35.61 | 0.15 | 1.06 | 33.03 | 32.12 | 7.73 | 19.09 | 1.36 |
| 2 | test_clean | 64.24 | 46.06 | 0.00 | 1.21 | 50.45 | 22.12 | 0.00 | 26.52 | 1.21 |
| 2 | train | 58.61 | 33.48 | 3.73 | 5.22 | 28.06 | 25.37 | 3.73 | 13.98 | 4.88 |
| 3 | test_aug | 11.90 | 0.48 | 8.57 | 45.24 | 2.14 | 33.33 | 10.48 | 8.33 | 45.95 |
| 3 | test_clean | 13.10 | 0.00 | 8.10 | 45.48 | 3.57 | 34.29 | 6.19 | 10.24 | 47.38 |
| 3 | train | 23.48 | 6.29 | 4.85 | 15.08 | 5.30 | 26.14 | 3.33 | 2.12 | 11.74 |
| 4 | test_aug | 42.05 | 23.85 | 3.85 | 23.33 | 23.33 | 24.87 | 6.15 | 3.33 | 17.69 |
| 4 | test_clean | 47.18 | 30.51 | 4.10 | 26.15 | 36.67 | 8.97 | 0.26 | 4.87 | 19.74 |
| 4 | train | 12.17 | 2.25 | 12.75 | 33.08 | 4.83 | 27.83 | 5.42 | 9.67 | 29.50 |
| ALL | test_aug | 31.07 | 15.87 | 3.73 | 25.87 | 16.13 | 30.44 | 7.69 | 8.53 | 24.27 |
| ALL | test_clean | 34.49 | 20.31 | 3.73 | 26.93 | 24.53 | 24.04 | 1.38 | 11.51 | 25.20 |
| ALL | train | 27.92 | 11.94 | 7.03 | 18.13 | 11.44 | 25.93 | 3.20 | 7.59 | 16.65 |

## Medians of numeric metrics

| Class | Dataset | `meanY` | `stdY` | `meanS` | `sharp_norm` | `noise_sigma` | `chroma_noise` | `min_side` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | test_aug | 96.56 | 53.59 | 65.70 | 0.35 | 6.00 | 1.31 | 38.5 |
| 0 | test_clean | 94.42 | 51.76 | 70.51 | 0.32 | 5.56 | 1.54 | 38.5 |
| 0 | train | 116.15 | 50.29 | 59.48 | 0.35 | 4.58 | 0.94 | 45.0 |
| 1 | test_aug | 108.75 | 55.01 | 55.85 | 0.33 | 5.19 | 1.11 | 43.0 |
| 1 | test_clean | 106.42 | 55.11 | 62.35 | 0.29 | 4.63 | 1.25 | 43.0 |
| 1 | train | 110.84 | 46.22 | 53.03 | 0.32 | 4.33 | 0.94 | 46.0 |
| 2 | test_aug | 52.26 | 33.05 | 54.68 | 0.22 | 2.48 | 0.52 | 38.0 |
| 2 | test_clean | 44.49 | 19.83 | 61.83 | 0.17 | 1.72 | 0.58 | 38.0 |
| 2 | train | 50.92 | 28.55 | 54.21 | 0.24 | 2.58 | 0.53 | 38.0 |
| 3 | test_aug | 117.26 | 57.79 | 46.97 | 0.25 | 3.88 | 0.83 | 53.0 |
| 3 | test_clean | 113.30 | 58.73 | 54.08 | 0.20 | 3.46 | 0.93 | 53.0 |
| 3 | train | 88.25 | 45.58 | 54.14 | 0.32 | 3.98 | 0.86 | 51.0 |
| 4 | test_aug | 70.29 | 38.03 | 74.08 | 0.33 | 4.05 | 0.79 | 41.0 |
| 4 | test_clean | 62.99 | 30.26 | 86.72 | 0.28 | 2.79 | 0.86 | 41.0 |
| 4 | train | 113.77 | 49.16 | 74.14 | 0.29 | 4.80 | 1.07 | 40.0 |
| ALL | test_aug | 85.82 | 44.79 | 56.49 | 0.28 | 4.05 | 0.77 | 42.0 |
| ALL | test_clean | 79.17 | 41.26 | 63.88 | 0.23 | 3.04 | 0.84 | 42.0 |
| ALL | train | 92.35 | 41.19 | 55.73 | 0.30 | 3.75 | 0.81 | 43.0 |

## meanY quantiles

| Class | Dataset | `0.05` | `0.25` | `0.50` | `0.75` | `0.95` |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | test_aug | 51.3 | 75.9 | 96.6 | 113.5 | 147.1 |
| 0 | test_clean | 46.3 | 84.2 | 94.4 | 101.1 | 121.7 |
| 0 | train | 74.5 | 99.2 | 116.1 | 143.3 | 183.6 |
| 1 | test_aug | 41.0 | 74.9 | 108.8 | 139.1 | 176.7 |
| 1 | test_clean | 37.7 | 72.5 | 106.4 | 135.1 | 177.8 |
| 1 | train | 44.5 | 76.1 | 110.8 | 144.2 | 192.1 |
| 2 | test_aug | 17.6 | 27.1 | 52.3 | 80.4 | 123.6 |
| 2 | test_clean | 17.4 | 21.5 | 44.5 | 70.7 | 111.5 |
| 2 | train | 14.7 | 29.3 | 50.9 | 91.8 | 171.4 |
| 3 | test_aug | 45.3 | 77.1 | 117.3 | 153.7 | 187.5 |
| 3 | test_clean | 46.9 | 71.8 | 113.3 | 155.9 | 184.6 |
| 3 | train | 32.2 | 61.8 | 88.3 | 121.8 | 177.3 |
| 4 | test_aug | 22.8 | 36.5 | 70.3 | 121.6 | 177.1 |
| 4 | test_clean | 22.2 | 32.1 | 63.0 | 116.8 | 172.2 |
| 4 | train | 46.2 | 80.8 | 113.8 | 156.9 | 202.4 |

## Related files

- [measurements_train_test_clean_test_aug.csv](measurements_train_test_clean_test_aug.csv): Per-image measurement table.
- [dist_train_test_clean_test_aug.png](dist_train_test_clean_test_aug.png): Plots comparing measurement distributions.
- [samples_train_test_clean_test_aug.png](samples_train_test_clean_test_aug.png): Example images from each dataset.
- [Dataset audit](../../reports/phase1_dataset_audit.md): explanation of the findings.
