# Homework 3 explained, step by step

This guide explains the task in Image Segmentation Assignment and the starter program in `segment.py`.

## The big idea

Image segmentation divides an image into groups of pixels. In this homework the groups come from **unsupervised clustering**: the algorithm groups pixels according to their feature values, without being taught the human-drawn answer. A cluster label is just an ID. Label 0 is not automatically “sky,” “object,” or “background.”

The human annotations are still important: they are the reference answers used to compare results. They must not be fed into the clustering algorithm.

## 1. Dataset and splits

The benchmark is BSDS500. Each image has several human segmentations because people can reasonably disagree about where one region ends and another begins.

- **Train:** the assignment asks you to use and report this official partition. These clustering methods do not learn one model across images; the starter code processes train images independently using the selected settings.
- **Validation:** use annotations from this split to choose settings such as the spatial weight λ. This is the only split the script uses to select λ.
- **Test:** keep this split out of setting selection. Score it after choosing settings on validation, and report it as the final held-out comparison.

The program expects matching image files and `.mat` annotation files under `BSDS500/data/images/<split>` and `BSDS500/data/groundTruth/<split>`. Its aggregate CSV records how many images were processed in every reported group. Set `MAX_IMAGES_PER_SPLIT` near the top of `segment.py` to 2 for a quick debugging run, or leave it at 0 to process every image.

### Resizing

The original images can contain many pixels, and clustering every pixel is expensive. By default, the script scales each image so its longest side is at most 160 pixels while preserving its aspect ratio. It uses bilinear interpolation for the color image. It uses nearest-neighbor interpolation for annotations, because annotation values are region IDs and should not be blended together. Report this choice and the resulting dimensions. Boundary tolerance is also measured at this resized resolution.

## 2. What is a pixel feature?

A clustering method needs a numeric vector for every pixel. The program converts RGB to Lab color and maps its channels approximately into `[0,1]`:

```text
color-only:       [L, a, b]
color + position: [L, a, b, λx, λy]
```

Here `x` and `y` are pixel coordinates normalized from 0 to 1 over the image. `λ` (“lambda”) is a spatial weight:

- λ = 0 means location has no effect; the pixel is grouped by color only.
- A larger λ makes distance in the image plane matter more. This often makes segments more spatially compact, but can divide a same-colored object into separate areas or weaken a color boundary.

The algorithm uses Euclidean distance (or its method-specific equivalent) on these features. Since color and position are scaled, λ controls their relative influence. The script tests λ values 0.25, 0.5, and 1.0 by default. It selects a value separately for each clustering algorithm by the average validation mIoU. Color-only always has λ=0.

## 3. The three clustering approaches

The required comparison holds K fixed across algorithms. The starter code compares **K=3, 4, 8, 12, and 20** on validation, from coarse to finer. It selects one common K using mean validation mIoU across the three color-only algorithms, with ties going to the smaller K. It then keeps that K fixed for all main method comparisons. This gives you a validation-based reason for your K choice and lets you explain how region detail changes as K increases. The test split does not take part in the choice.

The script first makes a K sweep for the three color-only algorithms. At the selected K, it makes the six main outputs: three algorithms times two feature types (color-only and color-plus-position). It also tries multiple λ values on validation for the spatial versions.

### A. MiniBatch K-Means

K-Means starts with K centers in feature space. It assigns each pixel to the nearest center, moves each center to the mean of its assigned pixels, and repeats. MiniBatch K-Means uses small batches to reduce computation. It is simple and fast, but tends to prefer compact, roughly round groups in feature space and can settle in a local solution.

The starter settings are k-means++ initialization, 3 initializations, batch size 2,048, at most 100 iterations, and seed 42.

### B. Gaussian Mixture Model (GMM)

A GMM models the feature distribution as K Gaussian distributions. For each pixel it estimates a probability for each Gaussian, then the script assigns the pixel to its most likely component. Compared with K-Means, GMM can model clusters with different spreads and shapes (here using diagonal covariance).

Fitting a GMM on every pixel is costly, so the program fits on a seeded random sample of at most 6,000 pixels and predicts a label for every pixel afterward. It uses diagonal covariance, one initialization, a small covariance regularizer, and up to 50 EM iterations. Mention the sampling in your report because it affects runtime and results.

### C. BIRCH

BIRCH incrementally summarizes nearby data into small subclusters and then forms the requested larger clusters. It is designed to work efficiently on larger data. Its result depends on its threshold and on the shape of the data; it does not guarantee visually meaningful object boundaries.

The starter settings are threshold 0.03 and branching factor 50. It requests K final clusters.

### What counts as a region?

The starter code treats all pixels with the same cluster ID as one segment. That cluster can appear in disconnected places, so one cluster label can look like several separate islands. The script records the number of unique labels as `actual_clusters`. Explain this definition in your report. If you decide instead to split clusters into connected components, do so for every method and explain how you keep the comparison fair.

## 4. How the metrics work

Each prediction is scored against **every human annotation** for that image. The program calculates each score for each reference, then averages those scores for the image. This acknowledges that there may be more than one reasonable segmentation.

### Mean Intersection over Union (mIoU)

For two regions A and B:

```text
IoU = area(A ∩ B) / area(A ∪ B)
```

Cluster IDs and human region IDs are arbitrary and usually differ. The code creates an IoU table between every predicted cluster and every reference region, then uses the Hungarian assignment algorithm to find the best one-to-one matching. Unmatched regions count as IoU zero. It averages matched IoUs. State this matching rule in the report because a different mIoU protocol can produce different values.

### Adjusted Rand Index (ARI)

ARI compares whether pairs of pixels are grouped together or separately in the predicted and human segmentations. It is invariant to the numeric cluster IDs and adjusts for agreement expected by chance. Higher is better; 1 means perfect agreement and values near 0 indicate chance-level agreement.

### Boundary F-score

The program marks a boundary wherever neighboring pixels have different labels. It checks whether predicted boundary pixels fall within a tolerance of a reference boundary and also whether reference boundaries are found by the prediction. It combines precision and recall with their harmonic mean. The default tolerance is 2 pixels after resizing. State both the tolerance and the resized resolution.

### Runtime and number of regions

Runtime measures clustering time per image (feature construction and scoring are not included). The CSV also records target K and actual unique labels. Compare quality and runtime together: a method may score slightly better but take longer, or produce less convincing boundaries despite a reasonable pixel score.

## 5. Selecting settings without data leakage

Data leakage happens when held-out test results influence choices that are supposed to be made beforehand. The script follows this order:

1. On validation, compare the color-only methods for each candidate K.
2. Select one common K with the highest mean validation mIoU averaged across methods. If scores tie, prefer smaller K.
3. At that K, try λ candidates for each method's color-plus-position variant.
4. Select the λ with the highest mean validation mIoU for each method. If scores tie, prefer the smaller λ.
5. Run color-only and the selected spatial version on train and test.
6. Use test results only as final evaluation; do not pick a method or parameter based on the test score.

Use the validation table to explain the selected λ. Use the test table to compare final performance. Do not silently change a method after seeing its test results.

## 6. What to include in the 3–5 page report

1. **Dataset and protocol:** source and terms, split counts, multiple annotations, resizing and preprocessing.
2. **Methods:** explain the three algorithms, Lab color features, normalized x/y, λ, fixed K, and how labels become segments.
3. **Parameter selection and reproducibility:** validation-only λ selection; Python and package versions; seed; every parameter; GMM pixel sampling; resize policy; commands.
4. **Results:** one table with all methods, feature settings, mIoU, ARI, boundary F-score, runtime per image, and actual cluster count. Include representative input, human annotation, and output visualizations.
5. **Discussion:** point out successful and failed examples. Discuss similar colors, within-object color changes, texture, region size, spatial compactness, ambiguous human boundaries, and quality/runtime trade-offs.
6. **Repository:** provide source, README, commands, plots, metrics, and selected parameter log. Add the dataset citation and terms.

The code writes `per_image_metrics.csv`, `aggregate_metrics.csv`, `selected_parameters.json`, `environment.json`, label maps, validation K-sweep figures, and test figures under `results/`. Use the validation rows in `aggregate_metrics.csv` and the K-sweep figures to explain the K and λ choices. Use the held-out test rows for the final method comparison. Inspect examples before writing conclusions. Do not fill the report with placeholder scores.

## 7. Optional graph cuts

Graph cuts are optional. A graph treats pixels or superpixels as nodes and connects neighbors with weights that encode similarity. A cut tries to separate groups by cutting low-similarity links. Energy-minimization methods combine a data term (how suitable a label is for a pixel) with a smoothness term (how much neighboring labels should agree). Graph cuts can improve boundaries when the affinity/energy is good, but add implementation and parameter complexity. First complete and understand the required clustering comparison; add graph cuts only if you can fully specify the graph, affinities, energy, and optimizer.

