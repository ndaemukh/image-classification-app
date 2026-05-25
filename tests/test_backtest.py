from image_classification.backtest import run_backtest


def test_backtest_is_callable():
    assert callable(run_backtest)
