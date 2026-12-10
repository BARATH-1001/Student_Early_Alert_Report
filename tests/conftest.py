import pytest

from earlyalert.config import load_config
from earlyalert.data.load import load_raw
from earlyalert.data.synthetic import make_synthetic_oulad
from earlyalert.features import build_features
from earlyalert.train import train


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    d = make_synthetic_oulad(tmp_path_factory.mktemp("raw"), n_per_presentation=120, seed=1)
    return load_raw(d)


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["mlflow"]["enabled"] = False
    c["model"]["lgbm"]["n_estimators"] = 50
    return c


@pytest.fixture(scope="session")
def features(raw, cfg):
    return build_features(raw, cfg["features"]["cutoff_day"])


@pytest.fixture(scope="session")
def trained(features, cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    model_path, reports = out / "model.joblib", out / "reports"
    metrics = train(features, cfg, model_path, reports)
    return {"model_path": model_path, "reports": reports, "metrics": metrics}
