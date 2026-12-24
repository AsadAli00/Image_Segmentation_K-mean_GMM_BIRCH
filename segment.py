# Homework 3: unsupervised image segmentation on BSDS500.

import csv
import json
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2lab
import sklearn
import skimage
from sklearn.cluster import Birch, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


SPLITS = ("train", "val", "test")
METHODS = ("kmeans", "gmm", "birch")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Main settings. Change these values here, like the constants in Homework 1.
ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "BSDS500"
OUTPUT_DIR = ROOT_DIR / "results"
K_VALUES = [3, 4, 8, 12, 20]
LAMBDA_VALUES = [0.25, 0.5, 1.0]
MAX_SIDE = 160
BOUNDARY_TOLERANCE = 2
SEED = 42
EXAMPLE_COUNT = 5
MAX_IMAGES_PER_SPLIT = 0  # Set to 2 for a small check. Use 0 for the full dataset.


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)


def image_path_for(stem, folder):
    for extension in IMAGE_EXTENSIONS:
        candidate = folder / f"{stem}{extension}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No image for {stem!r} in {folder}")


def resize_keep_aspect(array, max_side, nearest):
    """Resize an image/label map to max_side while keeping its aspect ratio."""
    if max_side == 0:
        return array.copy()
    height, width = array.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    if (new_width, new_height) == (width, height):
        return array.copy()
    if array.ndim == 2:
        pil_image = Image.fromarray(array.astype(np.int32), mode="I")
    else:
        pil_image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    resampling = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    resized = pil_image.resize((new_width, new_height), resample=resampling)
    return np.asarray(resized)


def read_rgb(path, max_side):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    rgb = resize_keep_aspect(rgb, max_side=max_side, nearest=False)
    return rgb.astype(np.float32) / 255.0


def ground_truth_items(value):
    """Turn scipy's several possible MATLAB struct shapes into dictionaries."""
    if isinstance(value, dict):
        # A simplified MATLAB struct may contain all annotations as arrays.
        seg = value.get("Segmentation", value.get("segmentation"))
        if seg is not None:
            seg_array = np.asarray(seg)
            if seg_array.ndim == 3:
                return [{"Segmentation": seg_array[:, :, i]} for i in range(seg_array.shape[2])]
            return [value]
        return []
    if isinstance(value, np.ndarray):
        items = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [value]
    result = []
    for item in items:
        if isinstance(item, dict):
            result.append(item)
        elif hasattr(item, "dtype") and getattr(item.dtype, "names", None):
            result.append({name: item[name] for name in item.dtype.names})
    return result


def read_references(mat_path, max_side):
    """Load every human segmentation in a BSDS500 ground-truth .mat file."""
    data = loadmat(mat_path, simplify_cells=True)
    if "groundTruth" not in data:
        raise ValueError(f"No 'groundTruth' variable in {mat_path}")
    items = ground_truth_items(data["groundTruth"])
    references = []
    for item in items:
        segmentation = item.get("Segmentation", item.get("segmentation"))
        if segmentation is None:
            continue
        segmentation = np.asarray(segmentation)
        # Rare MAT layouts can leave an extra singleton dimension.
        segmentation = np.squeeze(segmentation)
        if segmentation.ndim != 2:
            continue
        segmentation = resize_keep_aspect(segmentation, max_side=max_side, nearest=True)
        references.append(segmentation.astype(np.int32))
    if not references:
        raise ValueError(f"Could not find any 2D Segmentation annotations in {mat_path}")
    return references


def pixel_features(rgb, spatial_weight):
    """Return normalized Lab color features, optionally with weighted x/y."""
    height, width = rgb.shape[:2]
    lab = rgb2lab(rgb).astype(np.float32)
    # Put all three Lab channels in roughly [0, 1] ranges for interpretable scaling.
    color = np.stack(
        (lab[:, :, 0] / 100.0,
         (lab[:, :, 1] + 128.0) / 255.0,
         (lab[:, :, 2] + 128.0) / 255.0), axis=-1
    )
    if spatial_weight == 0:
        return color.reshape(-1, 3)
    y, x = np.mgrid[0:height, 0:width]
    x = x.astype(np.float32) / max(1, width - 1)
    y = y.astype(np.float32) / max(1, height - 1)
    xy = spatial_weight * np.stack((x, y), axis=-1)
    return np.concatenate((color, xy), axis=-1).reshape(-1, 5)


def cluster(features, method, k, seed):
    """Cluster every pixel, using a fixed seed and documented settings."""
    if method == "kmeans":
        model = MiniBatchKMeans(
            n_clusters=k, init="k-means++", n_init=3, max_iter=100,
            batch_size=2048, random_state=seed, reassignment_ratio=0.01,
        )
        labels = model.fit_predict(features)
    elif method == "gmm":
        rng = np.random.default_rng(seed)
        sample_count = min(6000, len(features))
        sample_indices = rng.choice(len(features), size=sample_count, replace=False)
        model = GaussianMixture(
            n_components=k, covariance_type="diag", reg_covar=1e-4,
            max_iter=50, n_init=1, random_state=seed,
        )
        model.fit(features[sample_indices])
        labels = model.predict(features)
    elif method == "birch":
        model = Birch(threshold=0.03, branching_factor=50, n_clusters=k)
        labels = model.fit_predict(features)
    else:
        raise ValueError(f"Unknown method: {method}")
    return np.asarray(labels, dtype=np.int32)


def mean_iou_matched(prediction, reference):
    """Mean IoU after one-to-one Hungarian matching of predicted/reference regions."""
    pred = prediction.reshape(-1)
    ref = reference.reshape(-1)
    pred_ids, pred_inverse = np.unique(pred, return_inverse=True)
    ref_ids, ref_inverse = np.unique(ref, return_inverse=True)
    counts = np.bincount(
        ref_inverse * len(pred_ids) + pred_inverse,
        minlength=len(ref_ids) * len(pred_ids),
    ).reshape(len(ref_ids), len(pred_ids)).astype(np.float64)
    unions = counts.sum(axis=1, keepdims=True) + counts.sum(axis=0, keepdims=True) - counts
    ious = np.divide(counts, unions, out=np.zeros_like(counts), where=unions > 0)
    size = max(ious.shape)
    square = np.zeros((size, size), dtype=np.float64)
    square[:ious.shape[0], :ious.shape[1]] = ious
    rows, cols = linear_sum_assignment(-square)
    # Unmatched predicted or reference regions are padded with IoU zero.
    return float(square[rows, cols].mean())


def boundary_map(labels):
    boundary = np.zeros(labels.shape, dtype=bool)
    horizontal = labels[:, 1:] != labels[:, :-1]
    vertical = labels[1:, :] != labels[:-1, :]
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    return boundary


def boundary_f_score(prediction, reference, tolerance):
    pred_boundary = boundary_map(prediction)
    ref_boundary = boundary_map(reference)
    pred_count = int(pred_boundary.sum())
    ref_count = int(ref_boundary.sum())
    if pred_count == 0 and ref_count == 0:
        return 1.0
    if pred_count == 0 or ref_count == 0:
        return 0.0
    distance_to_ref = distance_transform_edt(~ref_boundary)
    distance_to_pred = distance_transform_edt(~pred_boundary)
    precision = float(np.count_nonzero(pred_boundary & (distance_to_ref <= tolerance)) / pred_count)
    recall = float(np.count_nonzero(ref_boundary & (distance_to_pred <= tolerance)) / ref_count)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def score_prediction(prediction, references, tolerance):
    scores = []
    for reference in references:
        if reference.shape != prediction.shape:
            raise ValueError(f"Prediction {prediction.shape} and reference {reference.shape} differ")
        scores.append((
            mean_iou_matched(prediction, reference),
            float(adjusted_rand_score(reference.reshape(-1), prediction.reshape(-1))),
            boundary_f_score(prediction, reference, tolerance),
        ))
    values = np.asarray(scores, dtype=float)
    return {
        "miou": float(values[:, 0].mean()),
        "ari": float(values[:, 1].mean()),
        "boundary_f": float(values[:, 2].mean()),
        "n_references": len(references),
    }


def available_images(dataset_root, split):
    image_dir = dataset_root / "data" / "images" / split
    truth_dir = dataset_root / "data" / "groundTruth" / split
    if not image_dir.exists() or not truth_dir.exists():
        raise FileNotFoundError(
            f"Expected both {image_dir} and {truth_dir}. See README for the required BSDS500 layout."
        )
    result = []
    for mat_path in sorted(truth_dir.glob("*.mat")):
        image_path = image_path_for(mat_path.stem, image_dir)
        result.append((mat_path.stem, image_path, mat_path))
    if not result:
        raise FileNotFoundError(f"No .mat ground-truth files found in {truth_dir}")
    return result


def run_one(split, stem, image_path, mat_path, method, feature_type, weight, k):
    rgb = read_rgb(image_path, MAX_SIDE)
    references = read_references(mat_path, MAX_SIDE)
    features = pixel_features(rgb, weight if feature_type == "color_position" else 0.0)
    start = time.perf_counter()
    flat_labels = cluster(features, method, k, SEED)
    seconds = time.perf_counter() - start
    labels = flat_labels.reshape(rgb.shape[:2])
    scores = score_prediction(labels, references, BOUNDARY_TOLERANCE)
    row = {
        "split": split,
        "image": stem,
        "method": method,
        "features": feature_type,
        "lambda": float(weight if feature_type == "color_position" else 0.0),
        "target_k": k,
        "actual_clusters": int(np.unique(labels).size),
        "runtime_seconds": seconds,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        **scores,
    }
    return row, rgb, labels, references


def save_label_map(labels, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, labels.astype(np.uint16))


def save_example(rgb, references, outputs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = 2 + len(outputs)
    figure, axes = plt.subplots(1, columns, figsize=(3.0 * columns, 3.2), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("Input")
    axes[1].imshow(references[0], cmap="nipy_spectral", interpolation="nearest")
    axes[1].set_title("Human reference 1")
    for axis, (title, labels) in zip(axes[2:], outputs.items()):
        axis.imshow(labels, cmap="nipy_spectral", interpolation="nearest")
        axis.set_title(title)
    for axis in axes:
        axis.axis("off")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_k_sweep_example(rgb, reference, labels_by_method_k, k_values, path):
    """Show how increasing K changes the color-only segmentation for each method."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(METHODS), len(k_values) + 2,
        figsize=(2.25 * (len(k_values) + 2), 2.45 * len(METHODS)),
        constrained_layout=True,
    )
    for row_index, method in enumerate(METHODS):
        axes[row_index, 0].imshow(rgb)
        axes[row_index, 0].set_title("Input" if row_index == 0 else "")
        axes[row_index, 1].imshow(reference, cmap="nipy_spectral", interpolation="nearest")
        axes[row_index, 1].set_title("Human reference" if row_index == 0 else "")
        axes[row_index, 0].set_ylabel(method, fontsize=10)
        for col_index, k in enumerate(k_values, start=2):
            axes[row_index, col_index].imshow(
                labels_by_method_k[method][k], cmap="nipy_spectral", interpolation="nearest"
            )
            axes[row_index, col_index].set_title(f"K={k}" if row_index == 0 else "")
        for axis in axes[row_index]:
            axis.axis("off")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows):
    keys = ("split", "method", "features", "lambda", "target_k")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for key, items in sorted(groups.items(), key=lambda pair: str(pair[0])):
        item = dict(zip(keys, key))
        item["images"] = len(items)
        for metric in ("miou", "ari", "boundary_f", "runtime_seconds", "actual_clusters"):
            item[f"mean_{metric}"] = float(np.mean([row[metric] for row in items]))
        output.append(item)
    return output


def main():
    # Create output folders and make the random steps repeatable.
    set_seeds(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    selected_weights = {}
    k_values = sorted(set(K_VALUES))
    example_limit = MAX_IMAGES_PER_SPLIT or None

    if any(k < 2 for k in k_values):
        raise ValueError("Every value in K_VALUES must be at least 2")
    if any(weight <= 0 for weight in LAMBDA_VALUES):
        raise ValueError("Every value in LAMBDA_VALUES must be greater than 0")

    # Phase 1: compare a low-to-high K sweep using color-only features on validation.
    val_items = available_images(DATASET_DIR, "val")[:example_limit]
    print(f"Validation images: {len(val_items)}; comparing K values {k_values}")
    val_rows_by_k_method = {}
    for index, (stem, image_path, mat_path) in enumerate(val_items, start=1):
        labels_by_method_k = {method: {} for method in METHODS}
        example_rgb = None
        example_refs = None
        for k in k_values:
            for method in METHODS:
                row, rgb, labels, references = run_one(
                    "val", stem, image_path, mat_path, method, "color", 0.0, k
                )
                all_rows.append(row)
                val_rows_by_k_method.setdefault((k, method), []).append(row)
                labels_by_method_k[method][k] = labels
                example_rgb, example_refs = rgb, references
                save_label_map(labels, OUTPUT_DIR / "labels" / "val" /
                               f"{stem}_k{k}_{method}_color.npy")
        if index <= EXAMPLE_COUNT:
            save_k_sweep_example(
                example_rgb, example_refs[0], labels_by_method_k, k_values,
                OUTPUT_DIR / "figures" / f"validation_k_sweep_{stem}.png",
            )
        if index % 10 == 0 or index == len(val_items):
            print(f"  K sweep validation {index}/{len(val_items)}")

    # Pick one K for every method using average validation mIoU across the
    # three color-only algorithms. A tie is resolved in favor of smaller K.
    k_scores = []
    for k in k_values:
        method_scores = [
            float(np.mean([row["miou"] for row in val_rows_by_k_method[(k, method)]]))
            for method in METHODS
        ]
        k_scores.append((float(np.mean(method_scores)), k))
    selected_k_score, selected_k = sorted(k_scores, key=lambda pair: (-pair[0], pair[1]))[0]
    print(f"Selected common K: {selected_k} (validation mean mIoU={selected_k_score:.4f})")

    # Phase 2: with K fixed, use validation only to select lambda for each method.
    val_rows_by_setting = {}
    print(f"Validation images: tuning spatial weights at selected K={selected_k}")
    for index, (stem, image_path, mat_path) in enumerate(val_items, start=1):
        for method in METHODS:
            for weight in LAMBDA_VALUES:
                row, _, labels, _ = run_one(
                    "val", stem, image_path, mat_path, method, "color_position", weight, selected_k
                )
                all_rows.append(row)
                val_rows_by_setting.setdefault((method, weight), []).append(row)
                save_label_map(labels, OUTPUT_DIR / "labels" / "val" /
                               f"{stem}_k{selected_k}_{method}_color_position_lambda-{weight:g}.npy")
        if index % 10 == 0 or index == len(val_items):
            print(f"  lambda validation {index}/{len(val_items)}")

    for method in METHODS:
        candidates = []
        for weight in LAMBDA_VALUES:
            rows = val_rows_by_setting[(method, weight)]
            candidates.append((float(np.mean([row["miou"] for row in rows])), weight))
        # Stable tie-break: keep the smaller spatial weight when validation scores tie.
        best_score, best_weight = sorted(candidates, key=lambda pair: (-pair[0], pair[1]))[0]
        selected_weights[method] = float(best_weight)
        print(f"Selected lambda for {method}: {best_weight:g} (validation mean mIoU={best_score:.4f})")

    with (OUTPUT_DIR / "selected_parameters.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "k": selected_k,
            "k_candidates": k_values,
            "k_selection_metric": "mean validation mIoU across the three color-only algorithms; ties prefer smaller K",
            "selected_spatial_lambda_by_method": selected_weights,
            "lambda_selection_metric": "mean validation mIoU with one-to-one Hungarian region matching",
            "seed": SEED,
            "max_side": MAX_SIDE,
            "boundary_tolerance_resized_pixels": BOUNDARY_TOLERANCE,
            "methods": list(METHODS),
        }, handle, indent=2)
    with (OUTPUT_DIR / "environment.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "scikit_image": skimage.__version__,
            "pillow": PIL.__version__,
            "matplotlib": matplotlib.__version__,
        }, handle, indent=2)

    # Phase 2: apply only the validation-selected configurations to train and test.
    # The test annotations are used for final scoring only and never for selection.
    chosen_settings = [(method, "color", 0.0) for method in METHODS]
    chosen_settings += [(method, "color_position", selected_weights[method]) for method in METHODS]
    for split in ("train", "test"):
        items = available_images(DATASET_DIR, split)[:example_limit]
        print(f"{split.title()} images: {len(items)}; running the six selected settings")
        for index, (stem, image_path, mat_path) in enumerate(items, start=1):
            example_outputs = {}
            example_rgb = None
            example_refs = None
            for method, feature_type, weight in chosen_settings:
                row, rgb, labels, references = run_one(
                    split, stem, image_path, mat_path, method, feature_type, weight, selected_k
                )
                all_rows.append(row)
                save_label_map(labels, OUTPUT_DIR / "labels" / split /
                               f"{stem}_k{selected_k}_{method}_{feature_type}_lambda-{weight:g}.npy")
                if split == "test" and index <= EXAMPLE_COUNT:
                    tag = "color" if feature_type == "color" else f"spatial λ={weight:g}"
                    example_outputs[f"{method}\n{tag}"] = labels
                    example_rgb, example_refs = rgb, references
            if split == "test" and index <= EXAMPLE_COUNT:
                save_example(example_rgb, example_refs, example_outputs,
                            OUTPUT_DIR / "figures" / f"test_{stem}.png")
            if index % 20 == 0 or index == len(items):
                print(f"  {split} {index}/{len(items)}")

    write_csv(OUTPUT_DIR / "per_image_metrics.csv", all_rows)
    write_csv(OUTPUT_DIR / "aggregate_metrics.csv", aggregate_rows(all_rows))
    print(f"Done. Results are in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
