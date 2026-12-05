# Experiment log (feeds the technical report's justification section)

| # | date | commit | feature | model | PCA | model params | mean F1 ± std | pooled F1 | F1 per class 0-4 | Speed-20 recall | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-22 | aaccc0f | hog_hist | linsvc | - | C=0.01, class_weight=balanced, max_iter=10000 | 0.9623 ± 0.0133 | 0.9627 | 0.62 / 0.95 / 0.98 / 0.99 / 0.98 | 0.48 | sweep: no PCA |
| 2 | 2026-11-22 | aaccc0f | hog_hist | linsvc | 0.95 | C=0.01, class_weight=balanced, max_iter=10000 | 0.9626 ± 0.0145 | 0.9630 | 0.67 / 0.95 / 0.98 / 0.99 / 0.98 | 0.54 | sweep: PCA 0.95 |
| 3 | 2026-11-22 | aaccc0f | hog_hist | svm | - | C=10, class_weight=balanced | 0.9651 ± 0.0153 | 0.9656 | 0.61 / 0.96 / 0.98 / 1.00 / 0.99 | 0.44 | sweep: no PCA |
| 4 | 2026-11-22 | aaccc0f | hog_hist | svm | 0.95 | C=10, class_weight=balanced | 0.9666 ± 0.0151 | 0.9671 | 0.63 / 0.96 / 0.98 / 1.00 / 0.99 | 0.47 | sweep: PCA 0.95 |
| 5 | 2026-11-22 | aaccc0f | hog_hist | rf | - | class_weight=balanced_subsample, n_estimators=300 | 0.9570 ± 0.0156 | 0.9575 | 0.61 / 0.95 / 0.97 / 0.99 / 0.98 | 0.44 | sweep: no PCA |
| 6 | 2026-11-22 | aaccc0f | hog_hist | rf | 0.95 | class_weight=balanced_subsample, n_estimators=300 | 0.9023 ± 0.0244 | 0.9022 | 0.00 / 0.89 / 0.93 / 0.99 / 0.95 | 0.00 | sweep: PCA 0.95 |
| 7 | 2026-11-22 | aaccc0f | hog_hist | knn | - | weights=distance | 0.9223 ± 0.0300 | 0.9223 | 0.27 / 0.91 / 0.95 / 0.99 / 0.94 | 0.17 | sweep: no PCA |
| 8 | 2026-11-22 | aaccc0f | hog_hist | knn | 0.95 | weights=distance | 0.9234 ± 0.0292 | 0.9234 | 0.27 / 0.91 / 0.95 / 0.99 / 0.94 | 0.18 | sweep: PCA 0.95 |
| 9 | 2026-11-22 | aaccc0f | hog_hist | hgb | - | class_weight=balanced | 0.9719 ± 0.0091 | 0.9720 | 0.81 / 0.97 / 0.97 / 0.99 / 0.99 | 0.70 | sweep: no PCA |
| 10 | 2026-11-22 | aaccc0f | hog_hist | hgb | 0.95 | class_weight=balanced | 0.9354 ± 0.0194 | 0.9356 | 0.32 / 0.92 / 0.96 / 0.99 / 0.97 | 0.19 | sweep: PCA 0.95 |
| 11 | 2026-11-22 | aaccc0f | hog_hist | lr | - | class_weight=balanced, max_iter=2000 | 0.9721 ± 0.0106 | 0.9723 | 0.78 / 0.96 / 0.98 / 0.99 / 0.99 | 0.70 | sweep: no PCA |
| 12 | 2026-11-22 | aaccc0f | hog_hist | lr | 0.95 | class_weight=balanced, max_iter=2000 | 0.9711 ± 0.0118 | 0.9713 | 0.77 / 0.96 / 0.98 / 0.99 / 0.99 | 0.68 | sweep: PCA 0.95 |
| 13 | 2026-11-22 | aaccc0f | hog_hist | lr | - | C=0.1, class_weight=balanced, max_iter=2000 | 0.9718 ± 0.0113 | 0.9720 | 0.77 / 0.96 / 0.98 / 0.99 / 0.99 | 0.70 | C sweep |
| 14 | 2026-11-22 | aaccc0f | hog_hist | lr | - | C=10, class_weight=balanced, max_iter=2000 | 0.9720 ± 0.0103 | 0.9721 | 0.78 / 0.96 / 0.98 / 0.99 / 0.99 | 0.70 | C sweep |
| 15 | 2026-11-22 | aaccc0f | hog_hist | lr | - | C=100, class_weight=balanced, max_iter=2000 | 0.9720 ± 0.0103 | 0.9721 | 0.78 / 0.96 / 0.98 / 0.99 / 0.99 | 0.70 | C sweep |
| 16 | 2026-11-22 | aaccc0f | hog_hist | linsvc | - | C=0.1, class_weight=balanced, max_iter=10000 | 0.9619 ± 0.0139 | 0.9622 | 0.62 / 0.95 / 0.98 / 0.99 / 0.98 | 0.48 | C sweep |
| 17 | 2026-11-22 | aaccc0f | hog_hist | linsvc | - | class_weight=balanced, max_iter=10000 | 0.9619 ± 0.0139 | 0.9622 | 0.62 / 0.95 / 0.98 / 0.99 / 0.98 | 0.48 | C sweep |
| 18 | 2026-11-22 | aaccc0f | hog_hist | svm | - | C=100, class_weight=balanced | 0.9651 ± 0.0153 | 0.9656 | 0.61 / 0.96 / 0.98 / 1.00 / 0.99 | 0.44 | C sweep |
| 19 | 2026-11-24 | 7cfe0b0 | hog_hist | lr | - | class_weight=balanced, max_iter=2000 | 0.9721 ± 0.0106 | 0.9723 | 0.78 / 0.96 / 0.98 / 0.99 / 0.99 | 0.70 | main after merges, baseline check |
| 20 | 2026-11-26 | 807c717 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9735 ± 0.0138 | 0.9741 | 0.74 / 0.97 / 0.99 / 0.99 / 0.99 | 0.66 | holdout train: overlay removal (preprocess_pipeline) vs hog_hist baseline |
| 21 | 2026-11-26 | 807c717 | hog_hist | lr | - | class_weight=balanced, max_iter=2000 | 0.9669 ± 0.0161 | 0.9678 | 0.70 / 0.96 / 0.98 / 0.99 / 0.99 | 0.61 | holdout train: hog_hist baseline |
| 22 | 2026-11-26 | 807c717 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9735 ± 0.0138 | 0.9741 | 0.74 / 0.97 / 0.99 / 0.99 / 0.99 | 0.66 | fresh: hog_hist_clean lr |
| 23 | 2026-11-26 | 807c717 | hog_hist_clean | linsvc | - | C=0.01, class_weight=balanced, max_iter=10000 | 0.9623 ± 0.0249 | 0.9641 | 0.57 / 0.95 / 0.98 / 0.99 / 0.98 | 0.44 | fresh: hog_hist_clean linsvc |
| 24 | 2026-11-26 | 807c717 | hog_hist_clean | svm | - | C=10, class_weight=balanced | 0.9625 ± 0.0230 | 0.9642 | 0.50 / 0.96 / 0.98 / 1.00 / 0.99 | 0.33 | fresh: hog_hist_clean svm |
| 25 | 2026-11-26 | 807c717 | hog_hist_clean | rf | - | class_weight=balanced_subsample, n_estimators=300 | 0.9607 ± 0.0217 | 0.9623 | 0.56 / 0.95 / 0.98 / 1.00 / 0.99 | 0.39 | fresh: hog_hist_clean rf |
| 26 | 2026-11-26 | 807c717 | hog_hist_clean | knn | - | weights=distance | 0.9279 ± 0.0350 | 0.9297 | 0.26 / 0.92 / 0.96 / 0.99 / 0.95 | 0.17 | fresh: hog_hist_clean knn |
| 27 | 2026-11-26 | 807c717 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9736 ± 0.0177 | 0.9734 | 0.74 / 0.97 / 0.99 / 0.99 / 0.99 | 0.64 | holdout fold 3 (class-0 test track 00000_00005) |
| 28 | 2026-11-26 | e47fc79 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9632 ± 0.0154 | 0.9618 | 0.55 / 0.95 / 0.98 / 0.99 / 0.99 | 0.62 | fresh: hog_hist_clean lr aug3x class0, dataset defects [augment 3x class [0]] |
| 29 | 2026-11-26 | e47fc79 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9632 ± 0.0154 | 0.9618 | 0.55 / 0.95 / 0.98 / 0.99 / 0.99 | 0.62 | fresh: hog_hist_clean lr aug3x class0, dataset defects [augment 3x class [0]] |
| 30 | 2026-11-26 | e47fc79 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9632 ± 0.0154 | 0.9618 | 0.55 / 0.95 / 0.98 / 0.99 / 0.99 | 0.62 | fresh: hog_hist_clean lr aug3x class0, dataset defects [augment 3x class [0]] |
| 31 | 2026-11-26 | 5cc8a87 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9819 ± 0.0084 | 0.9820 | 0.78 / 0.98 / 0.99 / 1.00 / 0.99 | 0.70 | retrain after merging main preprocessing |
| 32 | 2026-11-26 | 5cc8a87 | hog_hist_clean | lr | - | class_weight=balanced, max_iter=2000 | 0.9819 ± 0.0084 | 0.9820 | 0.78 / 0.98 / 0.99 / 1.00 / 0.99 | 0.70 | retrain after merging main preprocessing |
| 33 | 2026-11-26 | 5cc8a87 | hog_hist_canonical | lr | - | class_weight=balanced, max_iter=2000 | 0.9845 ± 0.0088 | 0.9847 | 0.82 / 0.98 / 0.99 / 1.00 / 1.00 | 0.74 | phase1_hog_hist_canonical |
| 34 | 2026-11-28 | 4938c6c | hog_color_canonical | lr | - | C=0.005, class_weight=balanced, max_iter=2000 | 0.9847 ± 0.0108 | 0.9851 | 0.79 / 0.98 / 1.00 / 1.00 / 1.00 | 0.68 | phase1: spatial color + block_safe_std |
| 35 | 2026-11-28 | e5a8555 | hog_color_canonical | lr | - | C=0.002, class_weight=balanced, max_iter=2000 | 0.9888 ± 0.0067 | 0.9889 | 0.86 / 0.98 / 1.00 / 1.00 / 1.00 | 0.81 | phase2: 1x all-class strong aug [augment 1x class [0, 1, 2, 3, 4]] |
| 36 | 2026-11-28 | e5a8555 | hog_color_canonical | lr | - | C=0.002, class_weight=balanced, max_iter=2000 | 0.9862 ± 0.0070 | 0.9863 | 0.82 / 0.98 / 0.99 / 1.00 / 1.00 | 0.77 | phase2-hard: 2x multi-defect harsh aug [augment 2x class [0, 1, 2, 3, 4]] |
| 37 | 2026-11-28 | e5a8555 | hog_color_canonical | lr | - | C=0.0005, class_weight=balanced, max_iter=2000 | - | 0.9876 | 0.83 / 0.98 / 1.00 / 1.00 / 1.00 | 0.80 | phase2-hard: 2x harsh multi-defect aug, TA=0.9832, 12-Str=0.9022, 6-Hard=0.9223, 8-Uns=0.9299 [augment 2x class [0, 1, 2, 3, 4]] |
| 38 | 2026-11-29 | e5a8555 | hog_color_canonical | lr | - | C=0.0001, class_weight=balanced, max_iter=2000 | - | 0.9867 | 0.81 / 0.98 / 1.00 / 1.00 / 1.00 | 0.80 | phase2-hard FINAL (saved): 2x harsh multi-defect aug, TA=0.9837 (Mac 0.9657), 12-Str=0.9023, 6-Hard=0.9344, 8-Uns=0.9234 [augment 2x class [0, 1, 2, 3, 4]] |
| 39 | 2026-12-05 | e8031f8 | hog_color_canonical | lda | 600.0 | shrinkage=auto, solver=lsqr | 0.9890 ± 0.0077 | 0.9892 | 0.87 / 0.99 / 0.99 / 1.00 / 1.00 | 0.79 | phase3: non-LR Shrinkage-LDA PCA-600 [augment 2x class [0, 1, 2, 3, 4]] |
| 40 | 2026-12-05 | e8031f8 | hog_color_canonical | lr_svm | - | defaults | 0.9893 ± 0.0071 | 0.9895 | 0.85 / 0.99 / 1.00 / 1.00 / 1.00 | 0.76 | phase3: 0.6 LR(C=0.0001) + 0.4 PCA400 RBF-SVM(C=10) [augment 2x class [0, 1, 2, 3, 4]] |
