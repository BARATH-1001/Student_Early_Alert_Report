import json

import numpy as np
import pandas as pd

from earlyalert.evaluate import choose_threshold, compute_metrics
from earlyalert.monitoring import drift_report, psi_numeric
from earlyalert.predict import RiskModel


def test_threshold_meets_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    thr = choose_threshold(y, p, target_recall=0.8)
    assert compute_metrics(y, p, thr)["recall"] >= 0.8


def test_training_produces_artefacts_and_beats_random(trained):
    m = trained["metrics"]
    champion = m["models"][m["champion"]]["test"]
    assert champion["pr_auc"] > champion["base_rate"] + 0.1
    for f in ["metrics.json", "model_card.md", "fairness.csv", "test_predictions.parquet",
              "figures/pr_curve.png", "figures/shap_importance.png"]:
        assert (trained["reports"] / f).exists(), f
    json.loads((trained["reports"] / "metrics.json").read_text())


def test_scoring_and_reasons(trained, features):
    model = RiskModel.load(trained["model_path"])
    out = model.score(features.head(20))
    assert out["risk_score"].between(0, 1).all()
    assert set(out["risk_level"]) <= {"High", "Medium", "Low"}
    assert all(isinstance(r, list) and len(r) <= 3 for r in out["top_reasons"])


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    assert psi_numeric(a, pd.Series(rng.normal(size=5000))) < 0.05
    assert psi_numeric(a, pd.Series(rng.normal(1.0, 1, size=5000))) > 0.25


def test_drift_report_flags_shifted_feature(features):
    shifted = features.assign(total_clicks=features["total_clicks"] * 5)
    rep = drift_report(features, shifted, ["gender"], ["total_clicks", "active_days"])
    status = rep.set_index("feature")["status"]
    assert status["total_clicks"] == "DRIFT"
    assert status["active_days"] == "stable"
