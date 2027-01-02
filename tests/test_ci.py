import joblib

from ci.train_for_ci import OUTPUT


def test_model_artifact():
    assert OUTPUT.exists()
    assert hasattr(joblib.load(OUTPUT), "predict")
