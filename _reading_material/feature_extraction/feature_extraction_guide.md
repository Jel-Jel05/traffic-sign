# Feature Extraction Guide: Classical Traffic Sign Recognition

Five classes: Speed Limit 20, Speed Limit 30, No Heavy Trucks, Priority at Intersection, Go Straight.
Each method below has: goal, intuition, input, output, step-by-step approach, parameters, and pitfalls.

---

## 0. Conventions and Assumptions

**Assumed input from the (finished) preprocessing stage**
- A cropped sign image, resized to a fixed size `S x S` (examples below use `S = 64`), BGR uint8.
- Derived views you compute once and reuse:
  - `gray` (uint8), `hsv`, `lab`
  - `mask`: binary sign mask (1 inside the sign, 0 for background corners)
  - `inner`: the interior of the sign (ring/border removed), used for pictogram features

**Which problem each family solves**
- Color separates red-ringed signs, blue signs, and (depending on your dataset) the priority sign.
- Shape separates triangle/diamond from circle. Four of your five classes are probably circular, so shape alone is weak.
- Gradient and texture describe edges and strokes: truck vs arrow vs digits.
- Pictogram features tell Speed 20 from Speed 30. This is the hardest pair: same color, same shape, same ring, differing by one digit.

**Rules that apply to every block**
- Fit anything learned (scalers, PCA, k-means codebooks, GMMs) on the training set only, save it, and reload it in `predict.py`.
- Normalize each feature block separately (e.g. `StandardScaler` or L2) before concatenating, so a 1764-dim HOG block does not drown a 7-dim Hu block.
- Fix all random seeds (`random_state=0`) so two runs give identical predictions.
- Only count pixels inside `mask` for color statistics, so background corners do not leak in.

---

## 1. Color Features

**Overall goal:** capture what colors appear and where. Color is the cheapest and most reliable cue for the coarse split (red ring vs blue disc vs other).

### 1.1 Spatial HSV Histograms

**Intuition**
A global histogram says "20% red, 40% white" but not where. A red ring around a white center and a white ring around a red center have the same global histogram. Splitting the sign into a grid and histogramming each cell keeps layout information.

HSV is used because hue is separated from brightness, so shadow and glare change V far more than H.

**Input:** `hsv` image, `mask`.
**Output:** one vector. Example: 3x3 grid x (12 H bins + 4 S bins + 4 V bins) = 180 dims.

**Steps**
1. Convert to HSV (OpenCV: H in [0,179], S and V in [0,255]).
2. Divide the image into a `g x g` grid (start with 3x3).
3. For each cell, take the pixels inside `mask`.
4. Build a hue histogram (12 bins). Weight each pixel's vote by its saturation, because hue is unreliable at low saturation (white, gray and black pixels have arbitrary hue). Pixels with very low saturation go into separate "achromatic" bins instead.
5. Build coarse S and V histograms (4 bins each).
6. L1-normalize each cell's histogram (so cells with fewer mask pixels are not penalized).
7. Concatenate all cells.

**Pitfalls**
- Red wraps around hue 0 and 179. Use circular bins, or fold hue so that 170-179 and 0-10 land in the same bin.
- Glare turns red into white (low S, high V), which becomes a noisy cell. Saturation weighting reduces the damage.

### 1.2 Color Moments

**Intuition:** the mean, spread and skewness of each channel summarize a distribution in a few numbers. It is compact and not sensitive to bin choices.

**Input:** `lab` (or `hsv`), `mask`.
**Output:** 9 values per region (3 channels x mean, std, skewness). With 1 global region + 4 quadrants: 45 dims.

**Steps**
1. For each channel and region, gather masked pixel values.
2. Compute mean, standard deviation and skewness (`scipy.stats.skew`).
3. For hue, use circular statistics, or use Lab `a*`/`b*` instead (red has high `a*`, blue has low `b*`), which avoids the wraparound problem.
4. Concatenate.

### 1.3 Chromaticity / "Redness-Blueness" Maps

**Intuition:** raw channels shift with lighting. Dividing by the total intensity removes much of that. Red signs have R much larger than G and B; blue signs have B much larger than R and G. A per-pixel redness/blueness score becomes a clean image you can pool.

**Input:** BGR image, `mask`.
**Output:** pooled scores. Example: 2 maps x 3x3 grid = 18 dims.

**Steps**
1. Convert to float and compute `s = R + G + B + eps`.
2. Redness: `red = max(0, min(R - G, R - B)) / s`.
3. Blueness: `blue = max(0, B - R) / s` (or use `(B - max(R,G)) / s`).
4. Pool each map: mean per grid cell (and optionally the fraction of pixels above a threshold).

### 1.4 Radial Color Profile

**Intuition:** most signs have concentric structure: border ring, background, then the pictogram. Averaging color by distance from the center captures this structure and is rotation-stable.

**Input:** `hsv` or `lab`, `mask`.
**Output:** 4-5 rings x several quantities = about 20-30 dims.

**Steps**
1. Compute each pixel's normalized radius `rho = distance_to_center / max_radius` in [0, 1].
2. Divide into 4-5 concentric bins.
3. In each ring compute: mean redness, mean blueness, white fraction (low S, high V), dark fraction (low V).
4. Concatenate across rings.

**What color cannot do:** it cannot separate Speed 20 from Speed 30, and it cannot reliably separate the truck from other red-ring signs. Use it to lock down the coarse groups.

---

## 2. Shape Features

**Overall goal:** describe the outline (and filled silhouette) of the sign, independent of color.

**Shared first step: the binary mask.** Use the sign mask (from the color segmentation you already ran), clean it with morphological open/close, and keep the largest connected component. All methods below take this mask (or its contour) as input.

### 2.1 Hu Moments

**Intuition:** image moments are weighted sums of pixel positions, like computing the center of mass and spread of a shape. Hu combined normalized central moments into 7 numbers that stay (almost) unchanged under translation, scaling and rotation. A circle, a triangle and a diamond give clearly different values.

**Input:** binary mask (or the inner ink mask).
**Output:** 7 values.

**Steps**
1. `m = cv2.moments(mask, binaryImage=True)`.
2. `hu = cv2.HuMoments(m).flatten()`.
3. The values span many orders of magnitude, so apply `-sign(h) * log10(|h|)` (with a small epsilon) to each.
4. Standardize before feeding the classifier.

**Pitfalls:** only 7 dims and sensitive to noise on small or ragged masks. Good for circle vs triangle; poor for fine detail.

### 2.2 Zernike Moments

**Intuition:** think of a 2D Fourier transform, but on a disc. Zernike polynomials are orthogonal functions on the unit disc, ordered from coarse (degree 0, 1, 2: overall blob, offset, elongation) to fine (higher degree: lobes, corners). Because they are orthogonal, each moment adds new information with no redundancy. Taking the magnitude makes them rotation invariant.

**Input:** binary mask (silhouette) or the grayscale/binary inner pictogram.
**Output:** with maximum degree `N`, the number of moments is the count of `(n, m)` pairs with `m <= n`, `n - m` even. Degree 8 gives 25 dims; degree 12 gives 49 dims.

**Steps**
1. Move the origin to the centroid of the shape, and scale so the shape fits inside the unit disc (radius = distance to the farthest pixel, or half the image size).
2. For each `(n, m)`, compute `Z_nm = (n+1)/pi * sum over pixels in disc of f(x,y) * V*_nm(rho, theta)`.
3. Keep `|Z_nm|` (magnitude, which discards the rotation phase).
4. Stack into a vector.

**Implementation:** `mahotas.features.zernike_moments(im, radius, degree)` is the easiest path. Verify it installs on Python 3.13 in Phase 0; if not, implement it in NumPy (about 40 lines).

**Use it twice:** on the whole-sign mask (outline) and on the inner pictogram (content). The second use is more discriminative here.

### 2.3 Geometric Contour Descriptors

**Intuition:** hand-crafted measurements that answer simple questions: how round is it, how many corners, how filled is it?

**Input:** largest contour of the mask.
**Output:** about 8-10 scalars.

**Steps**
1. `cv2.findContours` on the mask; take the largest contour.
2. Compute:
   - Circularity `4*pi*Area / Perimeter^2` (1 for a perfect circle, about 0.6 for an equilateral triangle, about 0.78 for a square).
   - Vertex count: `cv2.approxPolyDP(contour, 0.02 * perimeter, True)`, then `len(result)`. 3 = triangle, 4 = diamond/square, 8+ = circle-like.
   - Solidity `Area / ConvexHullArea`.
   - Extent `Area / BoundingBoxArea`.
   - Aspect ratio of the bounding box.
   - Fill ratio of the minimum enclosing circle `Area / (pi r^2)`.
3. Optionally add a `HoughCircles` flag (circle found or not).

**Pitfalls:** vertex count is fragile when the contour is noisy or occluded; keep it as one feature among many instead of a hard rule.

### 2.4 Fourier Descriptors

**Intuition:** walk around the outline and treat each boundary point as a complex number `x + iy`. The sequence of these numbers is a signal; its Fourier transform describes the shape as a sum of ellipses of increasing frequency. Low frequencies = global shape; high frequencies = corners and roughness.

**Input:** ordered contour points.
**Output:** first `K` normalized magnitudes (K = 10-15).

**Steps**
1. Resample the contour to a fixed number of equally spaced points (e.g. 64).
2. Form `z[k] = x[k] + i*y[k]`.
3. Compute the FFT `Z`.
4. Drop `Z[0]` (the DC term, which encodes position, so this gives translation invariance).
5. Divide all by `|Z[1]|` (scale invariance).
6. Take magnitudes (this removes rotation and the choice of starting point).
7. Keep the first K values.

### 2.5 Radial (Centroid-Distance) Signature

**Intuition:** from the center, measure the distance to the boundary at each angle. A circle gives a flat line; a triangle gives 3 peaks; a diamond gives 4. It is the most visual and easily explainable shape feature, which helps in the oral discussion.

**Input:** contour, centroid.
**Output:** 36 or 72 values (or their FFT magnitudes for rotation invariance).

**Steps**
1. Compute the centroid.
2. For each angle `theta` in 0..360 in fixed steps, find the boundary distance (or the maximum contour distance within the angular bin).
3. Normalize by the maximum distance (scale invariance).
4. Optionally take the FFT magnitude of the signature and keep the first 8-10 coefficients (rotation invariance).

**Reality check:** all of Section 2 mostly answers "triangle/diamond or circle?". Keep it small (about 30-60 dims) and invest your effort in Sections 3 and 5.

---

## 3. Gradient Features

**Overall goal:** describe the strokes and edges inside the sign: where intensity changes and in which direction. Gradients are largely insensitive to uniform lighting shifts.

### 3.1 HOG (Histogram of Oriented Gradients): full walkthrough

**Intuition:** an edge is a place where intensity changes quickly, and its direction tells you the stroke orientation. HOG counts how much edge energy points in each direction within small local windows and arranges those counts spatially. It describes local shape ("a vertical stroke here, a diagonal there") while tolerating small shifts.

**Input:** grayscale `S x S` image.
**Output (64x64, 8 px cells, 2x2 blocks, 9 bins):** 7 x 7 blocks x 4 cells x 9 bins = 1764 dims.

**Steps**
1. Compute horizontal and vertical derivatives with the `[-1, 0, 1]` kernel.
2. Compute gradient magnitude and orientation per pixel (unsigned, 0-180 degrees).
3. Split the image into 8x8-pixel cells.
4. In each cell, build a 9-bin orientation histogram. Each pixel votes with its magnitude, split between the two nearest bins (bilinear interpolation).
5. Group cells into overlapping 2x2 blocks (stride = 1 cell).
6. L2-Hys normalize each block (L2 normalize, clip at 0.2, renormalize). This is what makes HOG robust to local contrast changes.
7. Concatenate all block vectors.

**Parameters to tune:** cell size (4/6/8), number of bins (9 or 12), block norm. For fine strokes such as digits, smaller cells (4x4 or 6x6) usually help; for overall layout, larger cells.

**Implementation:** `skimage.feature.hog(gray, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys')`.

### 3.2 Multi-Scale HOG

**Intuition:** one cell size sees one level of detail. Small cells capture stroke detail (digit curves); large cells capture layout (where the main mass is).

**Output:** concatenation of 2-3 HOGs, e.g. cell 4 (about 6400 dims at 64x64, so reduce with PCA), cell 8 (1764), cell 16 (144).

**Steps**
1. Compute HOG at each cell size on the same image.
2. Standardize each separately.
3. Concatenate, then apply PCA (or feature selection) to bring the dimension to a few hundred.

### 3.3 Color-Aware and Channel-Specific HOG

**Intuition:** gray conversion can erase edges between colors that happen to share the same luminance (e.g. a red ring on a gray background). Computing gradients on other channels avoids that.

**Variants**
- Per pixel, compute the gradient on each of R, G, B and keep the one with the largest magnitude (Dalal and Triggs' original color treatment).
- HOG on the saturation channel (highlights colored borders).
- HOG on the redness or blueness map from 1.3 (highlights exactly the structure that matters).

**Output:** one HOG per variant; concatenate or evaluate individually in ablations.

### 3.4 Inner-Region HOG

**Intuition:** the ring has strong, regular gradients that dominate the descriptor, but it is nearly identical across classes of the same color. Restricting HOG to the interior gives more of the descriptor's capacity to the pictogram.

**Steps**
1. Crop the central 60-70% of the image (or use the `inner` region from Section 5.1) and resize to a fixed size (e.g. 48x48).
2. Run HOG with small cells (4x4 or 6x6).
3. Concatenate with the full-image HOG.

### 3.5 Dense SIFT + Encoding (BoVW / VLAD / Fisher Vector)

**Intuition:** SIFT describes a local patch as a 128-number gradient histogram. Instead of one descriptor per image (HOG), you extract many from a dense grid and then summarize them using a learned "visual vocabulary". It is the strongest classical approach to image classification before deep learning, and it is allowed because nothing is pretrained.

**Input:** grayscale image.
**Output:** BoVW: K dims. VLAD: K x D dims. Fisher: 2 x K x D dims (D = descriptor dimension, possibly after PCA).

**Steps**
1. **Extract:** place keypoints on a dense grid (step 4-6 px, patch sizes 8 and 12). `cv2.SIFT_create().compute(gray, keypoints)` gives one 128-D descriptor per keypoint. Optionally apply RootSIFT (L1 normalize, then square root).
2. **Learn the vocabulary (training only):** collect descriptors from training images and run `MiniBatchKMeans(n_clusters=K, random_state=0)` with K = 64-256 (for Fisher: fit a diagonal-covariance GMM instead, after PCA to about 64 dims).
3. **Encode each image:**
   - BoVW: assign each descriptor to its nearest center; histogram of counts; L1/L2 normalize.
   - VLAD: for each cluster, sum the residuals (descriptor minus center) of the descriptors assigned to it; concatenate; apply power normalization (`sign(x)*sqrt(|x|)`) and L2 normalize.
   - Fisher: compute the gradient of the GMM log-likelihood w.r.t. means and variances; power and L2 normalize.
4. **Add spatial layout:** repeat the encoding over a 2x2 grid (spatial pyramid) and concatenate with the global one.

**Pitfalls**
- Images are small (64x64), so use a dense, fine grid.
- The codebook is part of your model: commit it and load it at prediction time.
- Fisher/VLAD vectors are large; a linear SVM or PCA works well afterwards.
- Heavier than HOG: check CPU time on the autograder.

---

## 4. Texture Features

**Overall goal:** describe local micro-structure (small patterns of intensity) and oriented stroke energy. Texture matters less for signs than for natural images, so treat these as complements to HOG, not replacements.

### 4.1 Local Binary Patterns (LBP)

**Intuition:** for each pixel, ask "is each neighbor brighter or darker than me?". The 8 yes/no answers form an 8-bit code that names the local pattern (flat, edge, corner, spot). Counting how often each pattern appears gives a texture signature. Because it only uses comparisons, it is unchanged by any monotonic brightness change (good against uneven lighting and glare).

**Input:** grayscale image (or `inner` region).
**Output:** a histogram per grid cell. Example: uniform LBP with P=8, R=1 gives 10 bins (rotation-invariant uniform) or 59 bins (non-rotation-invariant uniform); a 3x3 grid gives 90 or 531 dims.

**Steps**
1. For each pixel, sample P = 8 neighbors at radius R = 1.
2. Compare each neighbor to the center (1 if neighbor >= center, else 0) and pack bits into a code.
3. Map codes to "uniform" patterns: those with at most 2 bit transitions (circular). These are the meaningful ones (edges, corners, flats); all other codes go into one catch-all bin. `skimage.feature.local_binary_pattern(gray, P=8, R=1, method='uniform')` (10 bins) or `method='nri_uniform'` (59 bins).
4. Divide the image into a grid and compute a normalized histogram per cell.
5. Concatenate.

**Pitfalls:** blur destroys fine patterns, and noise creates random codes. Apply light Gaussian smoothing first, or use a larger radius (P = 16, R = 2).

### 4.2 Gabor Filter Bank

**Intuition:** a Gabor filter is a sine wave windowed by a Gaussian: it responds strongly to strokes of a specific orientation and thickness at a specific location. A bank of filters at several orientations and scales acts like a crude model of early visual cortex. Output energy per filter tells you "how much of this stroke type is here".

**Input:** grayscale image.
**Output:** with 4 scales x 6 orientations = 24 filters, using mean and std of the response magnitude: 48 dims globally, or 48 x (number of grid cells) with a spatial grid.

**Steps**
1. Build the kernels: `cv2.getGaborKernel(ksize, sigma, theta, lambd, gamma)` over orientations `theta` in {0, 30, ..., 150 degrees} and wavelengths `lambd` in {4, 6, 8, 12} px.
2. Convolve the image with each kernel (`cv2.filter2D`).
3. Take the response magnitude (use the real and imaginary pair for the magnitude if you have both).
4. For each filter response (optionally per grid cell) compute the mean and standard deviation.
5. Concatenate and standardize.

**Why it helps here:** digit strokes (curves vs horizontal bars), the truck's body, and the arrow shaft/head each have a different orientation-energy profile.

### 4.3 GLCM / Haralick Statistics (optional, low priority)

**Intuition:** count how often pixel intensity `i` sits next to intensity `j` at a given offset; summarize the resulting matrix with statistics like contrast, homogeneity, energy and correlation.

**Steps:** quantize gray to 16 levels, `skimage.feature.graycomatrix(distances=[1,2], angles=[0, pi/4, pi/2, 3pi/4])`, then `graycoprops` for each property. Output: 4 properties x 4 angles x 2 distances = 32 dims.

**Honest note:** expect little gain over LBP and Gabor on this dataset. Include only if ablations show it helps.

---

## 5. Pictogram Features

**Overall goal:** describe what is drawn inside the sign (digits, truck, arrow, intersection symbol). This is where Speed 20 vs Speed 30 is decided, so it deserves the most careful engineering.

### 5.1 Extracting a Clean Binary Pictogram

All of Section 5 depends on this step, so get it right first.

**Input:** `gray` (or the best-contrast channel), `mask`.
**Output:** binary image `ink` (1 = pictogram stroke) of fixed size, e.g. 32x32 or 48x48, plus its connected components.

**Steps**
1. **Remove the ring:** erode the sign mask by the ring thickness (a fixed fraction of the radius, e.g. 15-20%) to get the inner region; or mask out red/blue border pixels.
2. **Crop and resize** the inner region to a fixed size.
3. **Contrast-normalize:** CLAHE or a min-max stretch.
4. **Binarize:** Otsu (`cv2.threshold(..., cv2.THRESH_OTSU)`), or Sauvola (`skimage.filters.threshold_sauvola`, window about 15, k = 0.2) which handles uneven lighting better because it uses a local threshold.
5. **Normalize polarity:** the pictogram must always be the foreground. Black-on-white and white-on-blue signs have opposite polarity. A simple rule: the ink is the minority of pixels in the inner region, or the pixels that differ from the border-connected background (flood fill from the inner edge).
6. **Clean up:** remove components smaller than about 2% of the inner area; small open/close to remove speckles and fill pinholes.

**Pitfalls:** this is the step most affected by glare and blur. Check it visually on a grid of 50-100 images, including the worst ones, before building anything on top.

### 5.2 Zoning (Ink-Density Grid)

**Intuition:** divide the pictogram into zones and measure how much ink each contains. A "2" has heavy ink in the lower-left and along the bottom; a "3" has its mass on the right with an open left side. This is the classic feature for digit recognition (OCR) and is cheap, robust and easy to explain.

**Input:** `ink` (32x32 or 48x48).
**Output:** `g x g` values (4x4 = 16, 6x6 = 36, 8x8 = 64).

**Steps**
1. Slightly blur the binary image (or use the grayscale-weighted ink) to make it robust to 1-pixel shifts.
2. Divide into `g x g` cells.
3. For each cell compute the fraction of ink pixels.
4. Flatten.

### 5.3 Projection Profiles and Crossing Counts

**Intuition:** summing ink along rows gives a profile of "how much ink at each height"; summing along columns gives "how much at each horizontal position". Different symbols have different silhouettes in these profiles. Crossing counts add topology: scanning along a line, how many times do you enter and leave ink?

**Input:** `ink`.
**Output:** 16 horizontal-profile values + 16 vertical-profile values + crossing statistics (about 40 dims).

**Steps**
1. Row sums and column sums of `ink`.
2. Resample each profile to 16 bins and normalize by total ink (so it does not depend on stroke thickness).
3. Also compute profiles on the left half and right half separately.
4. Crossing counts: for several evenly spaced rows (and columns), count 0-to-1 transitions. Record the mean and max, or the counts per scan line.

**Why it helps:** the arrow is tall and narrow with a wide head at the top; the truck is wide and low; a "2" and a "3" produce different crossing counts on the middle and lower scan lines.

### 5.4 Component Analysis and Left-Digit Isolation

**Intuition:** both speed limits contain two digits, and the right one (a "0") is identical. Mixing the two digits into one descriptor dilutes the only discriminative signal. Isolate the left digit and describe it alone.

**Input:** `ink`, its connected components.
**Output:** per-component descriptors (about 15-30 dims).

**Steps**
1. Label connected components (`cv2.connectedComponentsWithStats` or `skimage.measure.label`).
2. Sort components by x-coordinate, left to right.
3. If the digits touch and merge into one component, split at the valley (minimum) of the vertical projection profile near the middle.
4. Take the leftmost digit region. Resize it to a fixed size (e.g. 24x16).
5. Compute on this region: zoning (5.2), profiles (5.3), Euler number (the count of components minus holes: "2" and "3" give 1, while the right-hand "0" gives 0), aspect ratio, solidity, and ink centroid.
6. Also keep global descriptors: component count, total ink fraction, bounding-box aspect ratio of all ink, ink centroid position relative to the sign center.

**Note on the Euler number:** compute it per digit, not for the whole image. Both "20" and "30" have the same total Euler number, which is why whole-image topology cannot separate them.

### 5.5 Skeleton and Topology Features

**Intuition:** thinning a stroke to a 1-pixel-wide skeleton removes thickness (which varies with blur and resolution) and leaves the structure: where strokes start, end and join.

**Input:** `ink` (or the left digit).
**Output:** about 6-10 scalars.

**Steps**
1. `skimage.morphology.skeletonize(ink)`.
2. For every skeleton pixel count its 8-neighbors: 1 neighbor = endpoint, 3 or more = junction.
3. Record: number of endpoints, number of junctions, skeleton length divided by sqrt(ink area), number of holes.
4. Optionally record the positions (normalized) of the endpoints.

**Pitfall:** skeletons produce spurious short branches on noisy or blurred input. Smooth first and prune branches shorter than a few pixels. Check empirically how well endpoint and junction counts separate "2" from "3" on your data before relying on them.

### 5.6 Class-Template and Discriminative-Region Features

**Intuition:** averaging many aligned training images of one class gives a blurry "prototype". Comparing a new image to each prototype gives a similarity score per class. For the hard pair (20 vs 30), go further: subtract the two prototypes and find the pixels where they differ most. Those pixels are where the answer lives, so measure ink only there.

**Input:** `ink` (aligned and resized), training prototypes.
**Output:** 5 correlation scores (one per class) + a few discriminative-region values (about 5-10 dims).

**Steps (training time)**
1. For each class, compute the mean `ink` image over its training samples (after the same preprocessing and alignment).
2. Compute `D = mean_20 - mean_30`.
3. Create two masks: pixels where `D` is strongly positive (typical for 20) and strongly negative (typical for 30), e.g. beyond one standard deviation of `D`.
4. Save the prototypes and masks.

**Steps (prediction time)**
1. Compute normalized cross-correlation between the image's `ink` and each prototype: 5 scores.
2. Compute the ink fraction inside the "20-region" mask and inside the "30-region" mask, and their difference.

**Pitfall:** it relies on good alignment from preprocessing. Compute the prototypes only on the training split to avoid leaking validation information.

---

## 6. Putting It Together

### 6.1 Suggested Feature Blocks

- **Color:** spatial HSV histogram (about 180), color moments (about 45), redness/blueness pooling (about 18), radial profile (about 20-30).
- **Shape:** Hu (7), Zernike on the outline (25), contour scalars (about 10), Fourier descriptors (10-15), radial signature (36-72).
- **Gradient:** HOG full-image, multi-scale HOG, inner-region HOG; optionally dense SIFT with VLAD or Fisher.
- **Texture:** uniform LBP grid (about 90), Gabor bank (48+).
- **Pictogram:** zoning (36-64), profiles and crossings (about 40), left-digit features (15-30), skeleton (6-10), template/discriminative (5-10), Zernike on the inner ink (25).

### 6.2 Which Feature Targets Which Confusion

- **Red ring vs blue disc:** color blocks (1.1, 1.3, 1.4).
- **Triangle/diamond vs circle:** shape blocks (2.3, 2.5), plus HOG layout.
- **Truck vs the other red-ring sign:** inner HOG, Gabor, Zernike on ink, profiles (wide, low silhouette).
- **Arrow vs everything else:** profiles, inner HOG, Hu/Zernike on ink.
- **Speed 20 vs 30:** left-digit zoning and profiles, skeleton/topology, inner HOG with small cells, discriminative-region features, small-cell dense SIFT.

### 6.3 Combining and Reducing

1. Standardize each block separately (fit on training only).
2. Optionally multiply each block by a weight (a hyperparameter) to balance blocks of different sizes; or reduce large blocks with PCA first.
3. Concatenate and train an RBF or linear SVM. Compare against late fusion: one classifier per block (probabilities), then average or stack.
4. Consider a two-stage design: stage 1 classifies into the coarse groups; stage 2 is a specialist for 20 vs 30 trained only on those two classes with pictogram-heavy features.

### 6.4 Evaluation and Report Material

- Use stratified k-fold cross-validation on the training set (not only one split).
- Report weighted F1 (the competition metric), the confusion matrix, and per-class precision/recall.
- Run ablations: each block alone, each block removed from the full set, and cumulative addition. This gives the quantitative justification for every decision, which is what the report and oral defense require.
- Augment the training set with synthetic blur, brightness changes, glare blobs and partial occlusion so the features are trained on the same defects as the hidden test set.

### 6.5 Engineering Checklist

- Every dependency must install on Python 3.13 via `requirements.txt` (OpenCV, scikit-image, scikit-learn, NumPy, SciPy are safe choices; check any extras such as mahotas).
- Save scalers, PCA, k-means/GMM and prototypes together with the classifier, and commit them.
- Fix all random seeds.
- Measure per-image prediction time on CPU only.
- Wrap feature computation so a failed image (for example, no contour found) returns a default vector instead of crashing `predict.py`; one crash scores zero for the whole submission.
