from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

from . import config
from .util import ensure_dirs, read_csv, write_csv


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
WASTE_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def extract_image_features_from_pil(image: Image.Image) -> dict[str, float]:
    rgb = image.convert("RGB").resize((160, 160))
    array = np.asarray(rgb, dtype=np.float32)
    gray = array.mean(axis=2)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    thumbnail = np.asarray(rgb.convert("L").resize((8, 8)), dtype=np.float32) / 255.0
    grad_x = np.abs(np.diff(gray, axis=1)).mean()
    grad_y = np.abs(np.diff(gray, axis=0)).mean()
    gradient_x = np.pad(np.abs(np.diff(gray, axis=1)), ((0, 0), (0, 1)), mode="edge")
    gradient_y = np.pad(np.abs(np.diff(gray, axis=0)), ((0, 1), (0, 0)), mode="edge")
    gradient_map = (gradient_x + gradient_y) / 2
    centered = gray - gray.mean()
    mask = centered > (gray.std() * 0.35)
    y_coords, x_coords = np.where(mask)
    if len(x_coords) > 0 and len(y_coords) > 0:
        box_width = (x_coords.max() - x_coords.min() + 1) / gray.shape[1]
        box_height = (y_coords.max() - y_coords.min() + 1) / gray.shape[0]
        foreground_ratio = float(mask.mean())
        center_x = float(x_coords.mean() / gray.shape[1])
        center_y = float(y_coords.mean() / gray.shape[0])
    else:
        box_width = 1.0
        box_height = 1.0
        foreground_ratio = 0.0
        center_x = 0.5
        center_y = 0.5
    gray_hist, _ = np.histogram(gray, bins=16, range=(0, 255), density=True)
    gray_hist = gray_hist[gray_hist > 0]
    gray_entropy = float(-(gray_hist * np.log2(gray_hist)).sum()) if len(gray_hist) else 0.0
    brightness_quantiles = np.quantile(gray / 255.0, [0.1, 0.5, 0.9])
    color_delta_rg = array[:, :, 0] - array[:, :, 1]
    color_delta_yb = 0.5 * (array[:, :, 0] + array[:, :, 1]) - array[:, :, 2]
    colorfulness = float(
        (np.hypot(color_delta_rg.std(), color_delta_yb.std()) / 255.0)
        + (0.3 * np.hypot(color_delta_rg.mean(), color_delta_yb.mean()) / 255.0)
    )
    edge_density = float(((np.abs(np.diff(gray, axis=1)) > 18).mean() + (np.abs(np.diff(gray, axis=0)) > 18).mean()) / 2)
    channel_features = {}
    for channel_name, channel_index in [("red", 0), ("green", 1), ("blue", 2)]:
        hist, _ = np.histogram(array[:, :, channel_index] / 255.0, bins=8, range=(0.0, 1.0), density=True)
        for bucket, value in enumerate(hist):
            channel_features[f"{channel_name}_hist_{bucket}"] = float(value)
    for index, value in enumerate(thumbnail.flatten()):
        channel_features[f"thumb_gray_{index:02d}"] = float(value)
    return {
        "width": float(image.width),
        "height": float(image.height),
        "aspect_ratio": float(image.width / max(image.height, 1)),
        "mean_red": float(array[:, :, 0].mean() / 255),
        "mean_green": float(array[:, :, 1].mean() / 255),
        "mean_blue": float(array[:, :, 2].mean() / 255),
        "std_red": float(array[:, :, 0].std() / 255),
        "std_green": float(array[:, :, 1].std() / 255),
        "std_blue": float(array[:, :, 2].std() / 255),
        "brightness": float(gray.mean() / 255),
        "brightness_p10": float(brightness_quantiles[0]),
        "brightness_p50": float(brightness_quantiles[1]),
        "brightness_p90": float(brightness_quantiles[2]),
        "contrast": float(gray.std() / 255),
        "edge_density": edge_density,
        "gradient_strength": float((grad_x + grad_y) / 510),
        "texture_energy": float(gradient_map.mean() / 255),
        "texture_std": float(gradient_map.std() / 255),
        "gray_entropy": gray_entropy,
        "saturation_mean": float(hsv[:, :, 1].mean()),
        "saturation_std": float(hsv[:, :, 1].std()),
        "value_mean": float(hsv[:, :, 2].mean()),
        "foreground_ratio": foreground_ratio,
        "foreground_box_width": float(box_width),
        "foreground_box_height": float(box_height),
        "foreground_center_x": center_x,
        "foreground_center_y": center_y,
        "colorfulness": colorfulness,
        **channel_features,
    }


def _image_features(path: Path) -> dict[str, float]:
    with Image.open(path) as image:
        return extract_image_features_from_pil(image)


def _fit_crop_box(image: Image.Image, crop_ratio: float = 0.92) -> tuple[int, int, int, int]:
    width, height = image.size
    crop_width = max(16, int(width * crop_ratio))
    crop_height = max(16, int(height * crop_ratio))
    left = max(0, (width - crop_width) // 2)
    top = max(0, (height - crop_height) // 2)
    return left, top, left + crop_width, top + crop_height


def _augmentation_variants(image: Image.Image) -> list[tuple[str, Image.Image]]:
    rgb = image.convert("RGB")
    variants = [("original", rgb.copy())]
    variants.append(("flip_lr", ImageOps.mirror(rgb)))
    variants.append(("light_rotate", ImageOps.fit(rgb.rotate(8, resample=Image.Resampling.BICUBIC), rgb.size)))
    variants.append(("center_crop", rgb.crop(_fit_crop_box(rgb)).resize(rgb.size)))
    variants.append(("bright_contrast", ImageEnhance.Contrast(ImageEnhance.Brightness(rgb).enhance(1.08)).enhance(1.12)))
    return variants


def augmented_feature_rows(row: pd.Series, variants_per_image: int = 2) -> list[dict]:
    image_path = Path(str(row.get("image_path", "")))
    if str(row.get("split", "")).lower() != "train" or not image_path.is_file() or variants_per_image <= 0:
        return []
    augmented_rows: list[dict] = []
    with Image.open(image_path) as image:
        variants = _augmentation_variants(image)[1 : variants_per_image + 1]
        for variant_name, variant_image in variants:
            features = extract_image_features_from_pil(variant_image)
            augmented_rows.append(
                {
                    "image_id": f"{row['image_id']}-{variant_name}",
                    "image_path": str(image_path),
                    "source_filename": image_path.name,
                    "split": "train",
                    "class_name": str(row["class_name"]),
                    "source_variant": variant_name,
                    **features,
                }
            )
    return augmented_rows


def _scan_waste_folders(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for split in ["train", "validation", "test"]:
        split_dir = root / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    features = _image_features(image_path)
                except Exception:
                    continue
                rows.append(
                    {
                        "image_id": f"{split}-{class_dir.name}-{len(rows) + 1:05d}",
                        "image_path": str(image_path),
                        "source_filename": image_path.name,
                        "split": split,
                        "class_name": class_dir.name,
                        **features,
                    }
                )
    return pd.DataFrame(rows)


def sample_source_data(rows_per_class: int = 24, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prototypes = {
        "cardboard": [0.58, 0.46, 0.32, 0.48, 0.17, 0.22],
        "glass": [0.62, 0.73, 0.76, 0.70, 0.20, 0.18],
        "metal": [0.64, 0.65, 0.67, 0.65, 0.24, 0.20],
        "paper": [0.84, 0.82, 0.76, 0.81, 0.12, 0.12],
        "plastic": [0.36, 0.53, 0.70, 0.54, 0.20, 0.16],
        "trash": [0.28, 0.26, 0.24, 0.26, 0.31, 0.28],
    }
    rows = []
    for class_name, base in prototypes.items():
        for index in range(rows_per_class):
            values = np.clip(np.array(base) + rng.normal(0, 0.045, len(base)), 0.02, 0.98)
            split = "train" if index < rows_per_class * 0.65 else "validation" if index < rows_per_class * 0.82 else "test"
            rows.append(
                {
                    "image_id": f"sample-{class_name}-{index:03d}",
                    "image_path": "",
                    "source_filename": f"sample_{class_name}_{index:03d}.png",
                    "split": split,
                    "class_name": class_name,
                    "width": float(rng.integers(320, 900)),
                    "height": float(rng.integers(320, 900)),
                    "aspect_ratio": float(rng.uniform(0.75, 1.45)),
                    "mean_red": float(values[0]),
                    "mean_green": float(values[1]),
                    "mean_blue": float(values[2]),
                    "brightness": float(values[3]),
                    "contrast": float(values[4]),
                    "edge_density": float(values[5]),
                    "gradient_strength": float(np.clip(values[5] + rng.normal(0, 0.025), 0.01, 0.95)),
                }
            )
    return pd.DataFrame(rows)


def ingest(source_path: str | None = None) -> pd.DataFrame:
    ensure_dirs(config.DATA_DIRECTORIES)
    if source_path is not None:
        raw = read_csv(config.PROJECT_ROOT / pd.io.common.stringify_path(source_path))
    else:
        scanned = _scan_waste_folders(config.WASTE_RAW_DIR)
        if not scanned.empty:
            raw = scanned
        elif config.RAW_SOURCE_PATH.exists():
            existing = read_csv(config.RAW_SOURCE_PATH)
            raw = existing if {"image_id", "class_name"}.issubset(existing.columns) else sample_source_data()
        else:
            raw = sample_source_data()
    cleaned = raw.drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    write_csv(cleaned, config.CLEANED_DATA_PATH)
    if not config.RAW_SOURCE_PATH.exists():
        write_csv(raw, config.RAW_SOURCE_PATH)
    return cleaned


if __name__ == "__main__":
    ingest()
