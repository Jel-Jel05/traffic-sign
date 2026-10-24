# Analysis work to date

This file is the map of the analysis folder. It explains what each report, script, data table, and image contains so you can choose what to open. The analysis files were copied from the original project; the originals remain in place.

## Suggested reading order

1. [Dataset audit](reports/phase1_dataset_audit.md): understand the training data and its difficulties.
2. [Preprocessing recommendations](reports/preprocessing_recommendations.md): understand the proposed pipeline and which choices still need testing.
3. [First numerical summary](output/phase1/summary.md) and [defect follow-up](output/phase1/summary_b.md): inspect the evidence behind the reports.
4. [Test filtering report](output/test_filter_report.md): understand which original test classes were retained and how labels were mapped.
5. [Training/test comparison](output/compare/compare_train_test_clean.md), then [comparison including augmentation](output/compare/compare_train_test_clean_test_aug.md): inspect differences between datasets.

## File types

- `.md`: a written report or guide; open it in Markdown preview.
- `.py`: Python code used to generate or inspect results.
- `.csv`: a measurement table; open in a spreadsheet or load with Python.
- `.png`: a saved plot or grid of example images.
- `.npz`: a NumPy data archive used by code, not a written report.
- `.txt`: plain text extracted from the project brief.

## Using the copied scripts

The Python scripts are unchanged snapshots. Their paths assume the original project layout. To regenerate results, use the original scripts in `../../../analysis/` relative to this folder; they write to the original analysis output directory. CSV image paths retain their original locations. No measurements, model training, or timing benchmarks were rerun for organization or documentation cleanup.

Reports link to figures and scripts in this copy. Lecture and project-brief references point back to the original project documents.

## File-by-file guide

The index you are reading is `analysis/README.md`. The tables below explain every other file in this analysis folder.

## Written conclusions

| File | What it does or contains |
| --- | --- |
| [phase1_dataset_audit.md](reports/phase1_dataset_audit.md) | Main explanation of dataset findings, with examples; start here. |
| [preprocessing_recommendations.md](reports/preprocessing_recommendations.md) | Proposed preprocessing/features, tradeoffs, and experiments still needed. |

## Analysis scripts

| File | What it does or contains |
| --- | --- |
| [augment_test.py](scripts/augment_test.py) | Creates repeatable modified test images and an augmentation preview. |
| [compare_sets.py](scripts/compare_sets.py) | Compares training, filtered test, and available augmented test images; saves tables and plots. |
| [filter_test.py](scripts/filter_test.py) | Checks the class mapping, copies the matching test images, and writes filtered labels and a report. |
| [measure.py](scripts/measure.py) | Provides the shared measurement functions and flag rules used in dataset comparisons. |
| [phase1_audit.py](scripts/phase1_audit.py) | Inspects all training images and writes measurements, a summary, plots, and sample grids. |
| [phase1b_defects.py](scripts/phase1b_defects.py) | Adds defect scores and normalized sharpness; creates correction, resize, and duplicate-check previews. |
| [read_spec.py](scripts/read_spec.py) | Extracts text from the project PDF into spec.txt. |
| [verify_filtered.py](scripts/verify_filtered.py) | Creates a sample-image grid to visually check the filtered test classes. |

## Training-data audit outputs

| File | What it does or contains |
| --- | --- |
| [b_grid_blur_normalised.png](output/phase1/b_grid_blur_normalised.png) | Examples with low contrast-normalized sharpness scores. |
| [b_grid_crossclass_neardup.png](output/phase1/b_grid_crossclass_neardup.png) | Cross-class near-duplicate candidates; the audit judged these to be false matches. |
| [b_grid_occluder.png](output/phase1/b_grid_occluder.png) | Examples with large dark uniform regions, used to inspect the occlusion rule. |
| [b_grid_pixelated.png](output/phase1/b_grid_pixelated.png) | Examples with high equal-neighbor scores, used to inspect the pixelation rule. |
| [b_grid_random100.png](output/phase1/b_grid_random100.png) | 100 random images used for manual inspection of defects. |
| [b_grid_streaks.png](output/phase1/b_grid_streaks.png) | Examples selected by the unreliable streak detector; ordinary texture can trigger it. |
| [b_grid_washout.png](output/phase1/b_grid_washout.png) | Examples with a bright, weakly saturated appearance. |
| [b_preproc_preview.png](output/phase1/b_preproc_preview.png) | Side-by-side illumination corrections; visual changes do not establish accuracy gains. |
| [b_resolution_preview.png](output/phase1/b_resolution_preview.png) | Sign-digit appearance at candidate resize dimensions. |
| [fig_color_mean_images.png](output/phase1/fig_color_mean_images.png) | Color histograms and average/variation images for each class. |
| [fig_geometry.png](output/phase1/fig_geometry.png) | Plots of image dimensions, aspect ratios, and sign geometry. |
| [fig_illumination.png](output/phase1/fig_illumination.png) | Plots of brightness, contrast, and lighting variation. |
| [fig_perclass_box.png](output/phase1/fig_perclass_box.png) | Box plots comparing measurements across classes. |
| [grid_anisotropic.png](output/phase1/grid_anisotropic.png) | Examples whose gradients strongly favor one direction; candidates for inspection. |
| [grid_blurriest.png](output/phase1/grid_blurriest.png) | Lowest raw sharpness scores; these were confounded with darkness and are not confirmed blur. |
| [grid_brightest.png](output/phase1/grid_brightest.png) | Examples with the highest average brightness. |
| [grid_brightness_deciles.png](output/phase1/grid_brightness_deciles.png) | Examples across the brightness distribution, from dark to bright. |
| [grid_cross_track_neardups.png](output/phase1/grid_cross_track_neardups.png) | Similar-looking image candidates from different physical-sign tracks. |
| [grid_darkest.png](output/phase1/grid_darkest.png) | Examples with the lowest average brightness. |
| [grid_glare.png](output/phase1/grid_glare.png) | Examples with a high fraction of bright, weakly colored pixels. |
| [grid_largest.png](output/phase1/grid_largest.png) | Examples with the largest native dimensions. |
| [grid_lowcontrast.png](output/phase1/grid_lowcontrast.png) | Examples with little variation in brightness. |
| [grid_offcentre.png](output/phase1/grid_offcentre.png) | Examples where the detected color region is far from the crop center. |
| [grid_one_track.png](output/phase1/grid_one_track.png) | All frames of one sign, showing size changes and varying defects. |
| [grid_random_per_class.png](output/phase1/grid_random_per_class.png) | Random examples of every class for a general visual overview. |
| [grid_smallest.png](output/phase1/grid_smallest.png) | Examples with the smallest native dimensions. |
| [grid_suspicious.png](output/phase1/grid_suspicious.png) | Images where five cross-track neighbors disagree with the label; disagreement does not prove a wrong label. |
| [grid_uneven.png](output/phase1/grid_uneven.png) | Examples with large lighting differences around the border. |
| [per_image_stats.csv](output/phase1/per_image_stats.csv) | One row per training image containing the original measurements. |
| [per_image_stats_ext.csv](output/phase1/per_image_stats_ext.csv) | Training measurements extended with defect scores and follow-up fields. |
| [summary.md](output/phase1/summary.md) | Detailed first-audit tables: structure, size, lighting, quality, color, and early classification checks. |
| [summary_b.md](output/phase1/summary_b.md) | Follow-up defect flags, their limitations, and links to visual checks. |

## Dataset comparison outputs

| File | What it does or contains |
| --- | --- |
| [compare_train_test_clean.md](output/compare/compare_train_test_clean.md) | Training versus the five-class filtered test subset. |
| [compare_train_test_clean_test_aug.md](output/compare/compare_train_test_clean_test_aug.md) | Comparison adding modified versions of the same filtered test images. |
| [dist_train_test_clean.png](output/compare/dist_train_test_clean.png) | Plots comparing measurement distributions in training and filtered test images. |
| [dist_train_test_clean_test_aug.png](output/compare/dist_train_test_clean_test_aug.png) | Distribution plots including the modified test images. |
| [measurements_train_test_clean.csv](output/compare/measurements_train_test_clean.csv) | Per-image measurements for training and filtered test images. |
| [measurements_train_test_clean_test_aug.csv](output/compare/measurements_train_test_clean_test_aug.csv) | Per-image measurements for training, filtered test, and modified test images. |
| [samples_train_test_clean.png](output/compare/samples_train_test_clean.png) | Example training and filtered test images shown side by side. |
| [samples_train_test_clean_test_aug.png](output/compare/samples_train_test_clean_test_aug.png) | Example training, filtered test, and modified test images side by side. |
| [train_const_edge.png](output/compare/train_const_edge.png) | Training images with a nearly constant outer row or column, which may indicate padding. |

## Other saved outputs

| File | What it does or contains |
| --- | --- |
| [hog32_cache.npz](output/hog32_cache.npz) | Cached training and original-test HOG feature arrays used by the filtering analysis. |
| [spec.txt](output/spec.txt) | Text extracted from the project brief; use the PDF as the layout reference. |
| [test_augmented_preview.png](output/test_augmented_preview.png) | Examples showing the generated test-image modifications. |
| [test_filter_report.md](output/test_filter_report.md) | Source-to-project class mapping, supporting checks, and retained image counts. |
| [test_filtered_samples.png](output/test_filtered_samples.png) | Sample grid for checking the filtered test classes. |
