from image_classification import config
from image_classification.features import build_features
from image_classification.ingest import ingest
from image_classification.modeling import train_model


def test_pipeline_writes_image_classification_artifacts():
    ingest()
    features = build_features()
    report = train_model()

    assert not features.empty
    assert report["best_model"]
    for path in [
        config.PREDICTIONS_PATH,
        config.MODEL_ARTIFACT_PATH,
        config.MODEL_COMPARISON_PATH,
        config.EVALUATION_REPORT_PATH,
        config.CONFUSION_MATRIX_PATH,
        config.PER_CLASS_METRICS_PATH,
        config.MISCLASSIFIED_EXAMPLES_PATH,
        config.NEAREST_EXEMPLARS_PATH,
        config.CLASS_BALANCE_PATH,
        config.SUPPORT_DELTA_PATH,
        config.ERROR_TAXONOMY_PATH,
        config.TOP_CONFUSION_PAIRS_PATH,
        config.CALIBRATION_REPORT_PATH,
        config.GRAD_CAM_OUTPUTS_PATH,
    ]:
        assert path.exists()

    assert report["split_strategy"] in {"predefined_dataset_splits", "stratified_random_split"}
    assert "f1_macro" in report["metrics"]
    assert report["augmented_training_rows"] >= report["test_rows"]
    assert "ceiling_reached" in report
    assert "improvement_over_reference_f1_macro" in report
