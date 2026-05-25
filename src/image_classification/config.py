from __future__ import annotations

from pathlib import Path

PROJECT_NAME = "Image Classification App"
PACKAGE_NAME = "image_classification"
PROBLEM_TYPE = "classification"
TARGET_COLUMN = "class_name"
ID_COLUMNS: list[str] = ["image_id", "image_path", "source_filename", "split"]
BANNED_LEAKAGE_COLUMNS: list[str] = ["prediction", "predicted_value", "actual_value"]
LOCAL_FIRST_REFERENCE_F1_MACRO = 0.403
LOCAL_FIRST_IMPROVEMENT_TARGET = 0.05

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
TABLES_DIR = WAREHOUSE_DIR / "tables"
MODELS_DIR = DATA_DIR / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"
BACKTESTS_DIR = DATA_DIR / "backtests"
BET_LEDGERS_DIR = BACKTESTS_DIR / "bet_ledgers"
BANKROLL_CURVES_DIR = BACKTESTS_DIR / "bankroll_curves"
BACKTEST_REPORTS_DIR = BACKTESTS_DIR / "reports"
RESEARCH_DIR = DATA_DIR / "research"
LOGS_DIR = DATA_DIR / "logs"
SAMPLES_DIR = DATA_DIR / "samples"

RAW_SOURCE_PATH = RAW_DIR / "source_data.csv"
WASTE_RAW_DIR = RAW_DIR / "waste"
WASTE_TRAIN_DIR = WASTE_RAW_DIR / "train"
WASTE_VALIDATION_DIR = WASTE_RAW_DIR / "validation"
WASTE_TEST_DIR = WASTE_RAW_DIR / "test"
CLEANED_DATA_PATH = TABLES_DIR / "cleaned_data.csv"
FEATURES_PATH = TABLES_DIR / "features.csv"
PREDICTIONS_PATH = TABLES_DIR / "predictions.csv"
UPCOMING_FEATURES_PATH = TABLES_DIR / "upcoming_features.csv"
UPCOMING_PREDICTIONS_PATH = TABLES_DIR / "upcoming_predictions.csv"
RUNS_PATH = MODELS_DIR / "runs.jsonl"
EXPERIMENT_REGISTRY_PATH = MODELS_DIR / "experiment_registry.jsonl"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "model.joblib"
KERAS_MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "transfer_model.keras"
MODEL_REPORT_PATH = EXPERIMENTS_DIR / "model_report.json"
MODEL_COMPARISON_PATH = EXPERIMENTS_DIR / "model_comparison.csv"
EVALUATION_REPORT_PATH = EXPERIMENTS_DIR / "evaluation_report.json"
FEATURE_IMPORTANCE_PATH = EXPERIMENTS_DIR / "feature_importance.csv"
CONFUSION_MATRIX_PATH = EXPERIMENTS_DIR / "confusion_matrix.csv"
PER_CLASS_METRICS_PATH = EXPERIMENTS_DIR / "per_class_metrics.csv"
MISCLASSIFIED_EXAMPLES_PATH = EXPERIMENTS_DIR / "misclassified_examples.csv"
NEAREST_EXEMPLARS_PATH = EXPERIMENTS_DIR / "nearest_exemplars.csv"
CLASS_BALANCE_PATH = EXPERIMENTS_DIR / "class_balance.csv"
ERROR_TAXONOMY_PATH = EXPERIMENTS_DIR / "error_taxonomy.csv"
CALIBRATION_REPORT_PATH = EXPERIMENTS_DIR / "calibration_report.csv"
SUPPORT_DELTA_PATH = EXPERIMENTS_DIR / "support_deltas.csv"
TOP_CONFUSION_PAIRS_PATH = EXPERIMENTS_DIR / "top_confusion_pairs.csv"
GRAD_CAM_OUTPUTS_PATH = EXPERIMENTS_DIR / "grad_cam_outputs.csv"
TENSORFLOW_MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "transfer_model.keras"
TENSORFLOW_MODEL_REPORT_PATH = EXPERIMENTS_DIR / "tensorflow_model_report.json"
TENSORFLOW_PREDICTIONS_PATH = EXPERIMENTS_DIR / "tensorflow_predictions.csv"
TENSORFLOW_GRAD_CAM_PATH = EXPERIMENTS_DIR / "tensorflow_grad_cam_outputs.csv"
TENSORFLOW_GRAD_CAM_DIR = SAMPLES_DIR / "tensorflow_grad_cam"
BACKTEST_LEDGER_PATH = BET_LEDGERS_DIR / "ledger.csv"
BANKROLL_CURVE_PATH = BANKROLL_CURVES_DIR / "bankroll_curve.csv"
BACKTEST_REPORT_PATH = BACKTEST_REPORTS_DIR / "summary.json"

DATA_DIRECTORIES = [
    RAW_DIR,
    TABLES_DIR,
    ARTIFACTS_DIR,
    EXPERIMENTS_DIR,
    BET_LEDGERS_DIR,
    BANKROLL_CURVES_DIR,
    BACKTEST_REPORTS_DIR,
    RESEARCH_DIR,
    LOGS_DIR,
    SAMPLES_DIR,
]

BACKTEST_SETTINGS = {
    "starting_bankroll": 1000.0,
    "unit_size": 10.0,
    "decision_threshold": 0.5,
}
