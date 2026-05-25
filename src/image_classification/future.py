from __future__ import annotations

import joblib

from . import config
from .features import build_features
from .modeling import train_model
from .util import read_csv, write_csv


def score_upcoming(limit: int = 5):
    if not config.MODEL_ARTIFACT_PATH.exists():
        train_model()
    features = read_csv(config.FEATURES_PATH) if config.FEATURES_PATH.exists() else build_features()
    upcoming = features.head(limit).copy()
    write_csv(upcoming, config.UPCOMING_FEATURES_PATH)
    model = joblib.load(config.MODEL_ARTIFACT_PATH)
    x = upcoming.drop(columns=[column for column in [config.TARGET_COLUMN, "row_id", *config.ID_COLUMNS] if column in upcoming], errors="ignore")
    upcoming["prediction"] = model.predict(x)
    write_csv(upcoming, config.UPCOMING_PREDICTIONS_PATH)
    return upcoming


if __name__ == "__main__":
    score_upcoming()
