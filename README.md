# Homework 3 — Image Segmentation

This Asssignment is a reproducible starter implementation for the image Segmentation. It compares three unsupervised clustering algorithms (MiniBatch K-Means, Gaussian Mixture Models, and BIRCH) using color-only pixels and color-plus-position pixels.

## 1. Put BSDS500 in the expected folders

The script expects the BSDS500 data folder to have this layout:

```text
Assignment 3/
  BSDS500/
    data/
      images/
        train/       # image files, for example 100075.jpg
        val/
        test/
      groundTruth/
        train/       # matching .mat files, for example 100075.mat
        val/
        test/
```

Use the official train, validation, and test partitions. Keep the dataset's source and terms in your final report. This repository does not redistribute BSDS500.

## 2. Install the packages

From the `Assignment 3` folder, create or activate a Python environment, then run:

```powershell
python -m pip install -r requirements.txt
```

Python 3.10 or later is recommended.

## 3. Run the experiment

From the `Assignment 3` folder:

```powershell
python segment.py
```

The defaults compare K values `{3, 4, 8, 12, 20}` in increasing order using color-only features on validation images. The script selects one common K using mean validation mIoU averaged across the three algorithms (ties prefer the smaller K). At that K, it tests spatial weights λ in `{0.25, 0.5, 1.0}` and selects one λ per algorithm using validation mIoU. It then uses the selected K and settings on train and test. Test annotations do not select parameters.

The main settings are at the top of `segment.py`: `K_VALUES`, `LAMBDA_VALUES`, `MAX_SIDE`, and `SEED`. To try different K values, edit `K_VALUES`, for example `K_VALUES = [3, 4, 6, 8, 12]`. To run one K only, use `K_VALUES = [3]`.

For a quick pipeline check only, set `MAX_IMAGES_PER_SPLIT = 2` near the top of the file, then run:

```powershell
python segment.py
```

After the small check, set `MAX_IMAGES_PER_SPLIT = 0` and run the complete experiment. Do not use the debug run's scores as final assignment results. Record the chosen K, candidate values, and all other settings in the report.

## 4. What the code does

1. Converts each resized image to Lab color and maps L, a, and b into roughly `[0,1]` feature ranges.
2. Builds color-only features `[L,a,b]`, and color-plus-position features `[L,a,b,λx,λy]`, where x and y are normalized to `[0,1]`.
3. Clusters pixels with MiniBatch K-Means, a diagonal-covariance GMM, and BIRCH. GMM is fitted to a fixed-size random pixel sample for speed, then predicts labels for every pixel.
4. Scores each prediction against every human reference annotation and averages the scores for that image.
5. Matches predicted and reference regions one-to-one with the Hungarian algorithm for mIoU. ARI is calculated directly over pixels. Boundary F-score uses a two-pixel tolerance at the resized resolution by default.
6. Compares K values on validation using color-only results, chooses one shared K, then chooses λ per method using validation spatial-feature results. It applies the selected settings to train and test.

The color and position clustering methods return K cluster labels. A cluster can contain disconnected islands; this code treats all pixels with the same cluster label as one segment. The number of distinct labels is recorded as `actual_clusters` in the metrics.

## 5. Output files

The script creates `results/` with:

- `per_image_metrics.csv`: one row for each image and method setting, with mIoU, ARI, boundary F-score, runtime, and cluster count.
- `aggregate_metrics.csv`: mean metrics grouped by split, method, and feature setting.
- `selected_parameters.json`: candidate K values, validation-selected K and λ for each method, seed, resize rule, and boundary tolerance.
- `environment.json`: Python and package versions used for the run.
- `labels/`: NumPy label maps (`.npy`) for the processed images.
- `figures/`: validation figures showing how the color-only results change across K, plus test examples showing the input, one human reference, and all six selected outputs.

## 6. Reproducibility and interpretation

The random seed defaults to 42. MiniBatch K-Means and GMM receive that seed. GMM uses diagonal covariance, one initialization, and at most 50 EM iterations; it is fitted on at most 6,000 sampled pixels. MiniBatch K-Means uses k-means++ initialization, three initializations, batches of 2,048, and at most 100 iterations. BIRCH uses threshold 0.03 and branching factor 50. The run writes Python and main package versions to `environment.json`. For a full package record, run `python -m pip freeze > results/requirements-lock.txt`.

The resize uses bilinear interpolation for images and nearest-neighbor interpolation for annotations. Report this preprocessing and the effective image dimensions. Boundary tolerance is measured in resized pixels, so changing `MAX_SIDE` changes its meaning.

Use the validation results to discuss the choice of λ. Use test results once for the final comparison. Interpret the scores with the visual examples: clustering can group distant pixels of similar color, split one object with changing color, or draw boundaries that differ from human annotations. Human references are not identical, so the script averages each metric over the references instead of treating one annotation as uniquely correct.

## Dataset citation

Add the dataset citation and terms of use required by the BSDS500 distribution you obtained. Describe the partition counts and how the files were obtained in the report.
