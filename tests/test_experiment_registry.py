from image_classification.experiment_registry import list_experiments, register_experiment


def test_registry_functions_are_callable():
    assert callable(register_experiment)
    assert callable(list_experiments)
