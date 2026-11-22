# segment.py: Step-by-Step Guide

`segment.py` takes one raw sign image and returns masks that every later stage (feature extraction, classification) can rely on. The reference implementation is in `segment.py`; this guide explains what each function does, why, and how to tune it.

---

## 0. Contract and Design Principles

**Input:** one BGR image (any size; it is resized to 128x128 internally).

**Output (`SegResult`):**
- `G`: full geometric mask of the sign (a filled circle or triangle), including parts hidden by occluders.
- `inner`: `G` with the border ring removed, used as the pictogram region.
- `V`: soft validity weights in [0, 1], the trust placed in each pixel.
- `gray_norm`: locally contrast-normalized grayscale (undoes dark and bright overlays).
- `ring_vis`: 24 trust values, one per angular sector of the border ring (a ready-made feature).
- `shape`, `color`, `model`, `confidence`.

**Pipeline order:**
1. Illumination-robust color maps.
2. Adaptive binarization of the border color.
3. Boundary points of the colored regions.
4. Robust circle fit and robust triangle fit (RANSAC).
5. Model selection.
6. Snap the model to the outer edge of the border.
7. Render `G` and `inner`.
8. Validity from the border ring.
9. Local contrast normalization.

**Design principles**
- **Model-based, not blob-based:** a thresholded blob is corrupted by occluders and neighboring signs. A fitted circle or triangle ignores outliers and fills in hidden parts.
- **Soft over hard:** validity is a weight, not a yes/no decision.
- **Never crash:** if anything fails, fall back to a default centered circle with confidence 0.
- **Deterministic:** RANSAC uses a fixed seed.

---

## 1. Illumination-Robust Color Maps (`color_maps`)

**Goal:** get a per-pixel "how red / how blue is this" score that survives dark and bright overlays.

**Intuition**
- A dark translucent overlay multiplies R, G, B by roughly the same factor. Dividing by `R+G+B` cancels that factor, so ratios such as `R/(R+G+B)` stay almost the same.
- A bright overlay adds white, which does reduce the ratios, but a strongly red or blue pixel usually remains clearly red or blue.

**Steps**
1. Convert to float and add 1 (avoids division by zero): `R, G, B`.
2. `s = R + G + B`.
3. `red = clip(min(R-G, R-B) / s, 0, 1)`. This is high only when R beats both other channels.
4. `blue = clip((B - max(R,G)) / s, 0, 1)`.
5. Smooth each map with a Gaussian (sigma 1) to suppress noise.

**Why not hue thresholds?** Hue is unstable at low saturation, and red wraps around 0 and 179. These maps need no wraparound handling.

**Failure modes:** red or orange backgrounds (rooftops, cars) also score high. The model fit in Steps 4-6 and the center prior handle most of this.

---

## 2. Adaptive Binarization (`binarize`)

**Goal:** turn a color map into a mask of border-colored pixels.

**How Otsu works:** it tries every threshold and picks the one that maximizes the between-class variance, i.e. the one that best separates the histogram into "dark" and "bright" groups. It adapts to each image, which matters when overlays change the overall brightness.

**Steps**
1. Scale the map to 0-255.
2. Run Otsu to get threshold `t`.
3. Apply a floor: `t = max(t, 40)`. Without it, an image with no colored border would make Otsu split the noise and return a meaningless mask.
4. Threshold, then close with a 3x3 ellipse (bridges 1-pixel gaps).
5. Remove connected components smaller than 25 pixels (speckles).

**Choosing the sign color:** run this for both maps and keep the one with more pixels. If neither covers at least 1% of the image, go to the fallback.

**Parameters:** `COLOR_FLOOR` (raise it if background noise creeps in, lower it for very washed-out images), `MIN_COLOR_AREA`.

---

## 3. Boundary Points (`boundary_points`)

**Goal:** reduce the mask to a set of (x, y) edge points to fit shapes to.

**Steps**
1. `cv2.findContours` with `RETR_EXTERNAL` (outer contours only) and `CHAIN_APPROX_NONE` (all points).
2. Discard contours shorter than 20 points.
3. Stack all points from all components.

**Why external contours?** For a complete ring, the external contour is the outer edge, which is the true sign boundary. The inner edge of the ring is skipped. Partial arcs (from occlusion) still contribute both edges; Step 6 resolves that ambiguity.

**Note:** this includes points from neighboring signs. That is intentional: RANSAC will treat them as outliers.

---

## 4. Robust Circle Fit (`fit_circle`)

**Goal:** find the circle that best explains the boundary points, ignoring outliers and tolerating missing arcs.

**Why RANSAC?** A least-squares fit is dragged by every outlier (neighbor sign, occluder edge). RANSAC repeatedly fits on tiny random subsets and keeps the hypothesis supported by the most points, so outliers don't vote.

**Steps (repeated 300 times)**
1. Pick 3 random boundary points. Three non-collinear points define exactly one circle (`_circle_from_3`, solved with the circumcenter formula).
2. Reject implausible circles: radius outside `[0.2 S, 0.75 S]`.
3. Compute each boundary point's distance to the circle `| dist(point, center) - r |`. Points within 2 px are inliers.
4. Reject hypotheses with fewer than 15 inliers.
5. Score the hypothesis:
   - **Angular coverage:** how many of 36 angular bins (10 degrees each) contain at least one inlier. This rewards circles that wrap around the sign and prevents a short straight edge from being mistaken for a circle.
   - **Inlier count:** a small bonus of 0.05 per inlier.
   - **Center prior:** penalty proportional to the distance of the center from the image center.
6. Keep the best hypothesis.

**Refinement:** refit by least squares on the inliers only (`_kasa`). It solves `x^2 + y^2 = 2ax + 2by + c` as a linear system, then `r = sqrt(c + a^2 + b^2)`. This gives sub-pixel accuracy.

**How many iterations?** With 3 points per sample and an inlier ratio `w`, you need `log(1-p) / log(1-w^3)` iterations for confidence `p`. At 99% confidence, 300 iterations cover inlier ratios down to about 25%.

**Output:** `frac` (fraction of all boundary points that are inliers) and `cov` (angular coverage), both used in model selection.

---

## 5. Robust Triangle Fit (`fit_triangle`)

**Goal:** fit a triangle to a triangular border, even if a corner is hidden.

**Idea:** fit three lines and intersect them. If a corner is occluded, the two lines through its adjacent sides still intersect at the missing corner.

**Steps**
1. **RANSAC line fit** (`_fit_line`), repeated 150 times:
   - Pick 2 points, form the line, and count points within 1.5 px.
   - Require the inliers to span at least 25% of the image (so a short fragment can't win).
   - Refine the best line with `cv2.fitLine` on its inliers.
2. Remove the inliers of that line from the point set and repeat to get a second and third line.
3. Intersect line pairs to get 3 vertices.
4. **Validity checks** (reject if any fails):
   - Longest side / shortest side <= 1.6 (roughly equilateral, allowing perspective).
   - Area between 4% and 70% of the image.
   - Vertices not far outside the image.
5. Compute `frac` (fraction of points on the lines) and `cov` (fraction of the three lines with real support).

---

## 6. Model Selection (inside `segment`)

**Goal:** decide between circle and triangle.

**Rule:** `rank = frac * (0.5 + 0.5 * cov)`, plus a bias of 0.03 for circles. Pick the highest rank.
- A circle fitted to a triangle's boundary has a low inlier fraction (the triangle's sides do not follow a circle), and vice versa.
- If the best model has `frac < 0.35`, treat the fit as unreliable and use the fallback.

---

## 7. Snapping to the Outer Edge (`refine_scale`)

**Goal:** the fit may land on the inner edge of the ring (when only partial arcs were available). We want the outer edge of the sign.

**Steps**
1. Sample the model's perimeter at 31 scales between 0.75x and 1.35x.
2. At each scale, compute **coverage** = fraction of perimeter points that fall on border-colored pixels.
3. Find the scale with maximum coverage (this is inside the ring).
4. Walk outward while coverage stays above half the maximum.
5. Stop at the first scale where it drops below. That is the outer edge.
6. Rescale the model (`apply_scale`).

**Why this works:** the border color occupies a band. Perimeter coverage is high through the band and falls to near zero beyond it.

**Risk:** a neighboring sign touching the border can extend the walk. The upper limit of 1.35 bounds the damage.

---

## 8. Rendering `G` and `inner` (`render_G`, `_finish`)

**Steps**
1. Fill the circle (`cv2.circle`) or triangle (`cv2.fillConvexPoly`) to get `G`.
2. Compute the equivalent radius `r_eq = sqrt(area / pi)`.
3. Distance transform of `G` (distance of each pixel to the sign boundary).
4. `inner = G & (distance > ring_fraction * r_eq)`, with ring fractions of 0.20 (circle) and 0.12 (triangle).

**Why it's useful:** `G` is complete even where the occluder hides the border, so shape features (Hu, Zernike, contour) are computed on a clean shape. The `inner` mask removes the ring so pictogram features describe only the content.

---

## 9. Validity from the Border Ring (`ring_validity`)

**Goal:** a soft map of how trustworthy each region is.

**Key insight:** the border ring is a single uniform color. So any variation in the ring is either an occluder or noise. This gives a clean measurement of overlays, which the interior (with ink, digits, etc.) cannot.

**Steps**
1. Ring region = `G` minus `inner`.
2. Divide the ring into 24 angular sectors around the model center.
3. For each sector measure:
   - **Visibility:** fraction of ring pixels that are still border-colored. A bright overlay washes out the color, so visibility drops.
   - **Brightness gain:** median V (brightness) of the colored ring pixels, divided by a reference (80th percentile over sectors). A dark overlay keeps the color but lowers brightness.
4. Normalize visibility by its 90th percentile (so the ring's natural thickness mismatch doesn't count as occlusion).
5. Sector weight `w = visibility * clip((gain - 0.35) / 0.45, 0, 1)`.
6. Interpolate sector weights over angle for every pixel (periodic interpolation), blur slightly (sigma 1.5), and multiply by `G`.

**Outputs:**
- `V`: per-pixel validity map.
- `ring_vis`: the 24 sector weights, a feature in its own right.

**Important assumption:** the overlay covers a wedge (everything at that angle). Real overlays are arbitrary shapes, so `V` is coarse. If the debug overlays show it is too crude for your data, refine `V` inside `inner` using local statistics (for example, flag pixels whose normalized brightness is anomalous relative to a smooth fit).

---

## 10. Local Contrast Normalization (`local_norm`)

**Goal:** undo overlays inside the sign so pictogram binarization works.

**Idea (normalized convolution):** compute a local mean and local standard deviation using only pixels inside `G`, then output `(pixel - mean) / std`.
- A dark overlay multiplies intensities by `a < 1`: mean and std both scale by `a`, so the ratio is unchanged.
- A bright overlay adds an offset: the mean absorbs it, and the std stays.
- Normalized convolution divides by the blurred mask, so pixels outside `G` do not pollute the statistics near the border.

**Steps**
1. Convert to float in [0, 1].
2. `den = blur(G)`, `mu = blur(gray * G) / den`, `var = blur((gray - mu)^2 * G) / den`.
3. `out = (gray - mu) / sqrt(var + 0.001)`.
4. Squash to [0, 1] with `0.5 + 0.25 * out`, clip, multiply by `G`.

**Parameter:** the blur sigma is `r_eq / 3`. Too small and the digit strokes get flattened; too large and overlay edges leak through.

**Limit:** exactly at an overlay's edge, the local window spans two regimes, which creates a halo. Down-weight those pixels using `V`.

---

## 11. Fallback and Robustness

- If the color area is too small, there are too few boundary points, no model fits, or `frac < 0.35`, return a centered circle of radius 0.45 S with confidence 0 and `shape = 'fallback'`.
- Downstream code should read `confidence`. For fallback images, use the global features only (no mask-dependent features) or rely on the classifier trained with augmented data.
- Wrap each `segment` call in `try/except` inside `predict.py`. A single exception must never abort the CSV.

---

## 12. Using the Outputs Downstream

- **Color histograms:** weight by `V` and restrict to `G`.
- **Shape features:** compute Hu/Zernike/Fourier on `G`; use `model['type']` and `confidence` as features.
- **Pictogram:** run Otsu/Sauvola on `gray_norm` inside `inner`, weighted by `V`.
- **HOG:** compute on `gray_norm`, multiplying gradient magnitudes by `V`.
- **Visibility features:** append `ring_vis` (24 values) and the mean of `V` inside `inner`.
- **Training:** apply the same segmentation to the training set, and augment with synthetic occluders before segmenting, so `V` is exercised during training.

---

## 13. Tuning and Validation Protocol

**Do this first on real data**
1. Run `python segment.py --input-dir <train images> --out-dir debug/`. Each debug image shows the `G` contour (green), `inner` (blue tint) and low-validity regions (red tint).
2. Inspect 100 images, including the worst ones. Count failures by type: wrong sign picked, circle too small or too large, triangle misfit, overlay not detected.
3. Hand-label about 30 images with a circle or polygon, and report the IoU of `G` (a number for your report).
4. Run an ablation of the full pipeline's weighted F1 with and without masks.

**Parameter map**
- Wrong sign chosen (neighbor wins): raise the center-prior weight in `fit_circle`, or add a size prior.
- Circle slightly too small/large: adjust `refine_scale` (threshold 0.5, range 0.75-1.35).
- Missed border color on washed-out images: lower `COLOR_FLOOR`.
- Noise creates false borders: raise `COLOR_FLOOR` or the component size limit (25).
- Triangle rejected on real images: relax the side-ratio limit (1.6) or the area limits.
- Overlay detection too aggressive or too weak: tune the gain mapping `(gain - 0.35) / 0.45`.

---

## 14. Known Limitations (be ready to discuss these)

- **Tested only on synthetic images** (drawn red/blue signs with added dark overlays, bright overlays, a neighboring sign and noise): `G` IoU was 0.95-1.00 for circles and 0.99 for triangles. This is a sanity check, not evidence for your real dataset.
- **Wedge assumption** in `V` (Section 9).
- **Resizing** a non-square image to 128x128 distorts the shape. If your images are not square, pad instead of stretching.
- **Signs whose border is not red or blue** (or whose border is mostly hidden) fall back to the default circle.
- **Red pictogram content** (for example a red car icon inside the sign) can add boundary points. The fit tolerates this as outliers, but check these images visually.
- **Speed:** about 300 RANSAC iterations plus a few morphological operations per image, well within CPU limits, but measure it on your machine.
