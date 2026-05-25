from __future__ import annotations

from image_classification.backtest import run_backtest
from image_classification.features import build_features
from image_classification.future import score_upcoming
from image_classification.ingest import ingest
from image_classification.modeling import train_model


def refresh_pipeline() -> dict:
    ingest()
    build_features()
    report = train_model()
    backtest = run_backtest()
    upcoming = score_upcoming()
    return {"report": report, "backtest": backtest, "upcoming_rows": len(upcoming)}
