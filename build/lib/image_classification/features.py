from __future__ import annotations

import pandas as pd

from . import config
from .ingest import augmented_feature_rows, ingest
from .util import coerce_numeric, read_csv, write_csv


def build_features() -> pd.DataFrame:
    cleaned = read_csv(config.CLEANED_DATA_PATH) if config.CLEANED_DATA_PATH.exists() else ingest()
    features = cleaned.copy()
    if "source_variant" not in features.columns:
        features["source_variant"] = "original"
    if {"width", "height"}.issubset(features.columns):
        features["image_area"] = pd.to_numeric(features["width"], errors="coerce") * pd.to_numeric(
            features["height"], errors="coerce"
        )
    if {"mean_red", "mean_green", "mean_blue"}.issubset(features.columns):
        features["color_variance"] = features[["mean_red", "mean_green", "mean_blue"]].var(axis=1)
        features["green_blue_ratio"] = features["mean_green"] / features["mean_blue"].replace(0, 0.01)
    augmented_rows: list[dict] = []
    if {"image_id", "image_path", "split", config.TARGET_COLUMN}.issubset(features.columns):
        for row in features.itertuples(index=False):
            augmented_rows.extend(augmented_feature_rows(pd.Series(row._asdict()), variants_per_image=2))
    if augmented_rows:
        augmented = pd.DataFrame(augmented_rows)
        augmented["image_area"] = pd.to_numeric(augmented["width"], errors="coerce") * pd.to_numeric(
            augmented["height"], errors="coerce"
        )
        augmented["color_variance"] = augmented[["mean_red", "mean_green", "mean_blue"]].var(axis=1)
        augmented["green_blue_ratio"] = augmented["mean_green"] / augmented["mean_blue"].replace(0, 0.01)
        features = pd.concat([features, augmented], ignore_index=True)
    features = coerce_numeric(features, exclude=[config.TARGET_COLUMN, *config.ID_COLUMNS, "source_variant"])
    features = features.drop(columns=[column for column in config.BANNED_LEAKAGE_COLUMNS if column in features], errors="ignore")
    features = features.copy()
    if "row_id" not in features.columns:
        features.insert(0, "row_id", range(1, len(features) + 1))
    write_csv(features, config.FEATURES_PATH)
    return features


if __name__ == "__main__":
    build_features()
