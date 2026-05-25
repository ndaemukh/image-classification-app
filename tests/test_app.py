from image_classification_app.jobs import refresh_pipeline
from image_classification_app.readers import read_predictions


def test_app_helpers_are_callable():
    assert callable(refresh_pipeline)
    assert callable(read_predictions)
