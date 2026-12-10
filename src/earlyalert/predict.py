"""Inference helpers shared by the batch pipeline, the API and the dashboard."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from earlyalert.explain import RiskExplainer


def risk_level(score: float, threshold: float) -> str:
    if score >= (1 + threshold) / 2:
        return "High"
    if score >= threshold:
        return "Medium"
    return "Low"


class RiskModel:
    """Wraps the saved bundle: pipeline + business threshold + metadata."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.threshold = bundle["threshold"]
        self.cat, self.num = bundle["cat"], bundle["num"]
        self.features = self.cat + self.num

    @classmethod
    def load(cls, path: str | Path) -> RiskModel:
        return cls(joblib.load(path))

    @cached_property
    def explainer(self) -> RiskExplainer:
        return RiskExplainer(self.pipeline, self.cat, self.num, self.bundle.get("background"))

    def prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [f for f in self.features if f not in X.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        X = X[self.features].copy()
        for c in self.cat:
            X[c] = X[c].astype("object").where(X[c].notna(), None)
        for c in self.num:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        return X

    def score(self, X: pd.DataFrame, explain: bool = True, k: int = 3) -> pd.DataFrame:
        X = self.prepare(X)
        proba = self.pipeline.predict_proba(X)[:, 1]
        out = pd.DataFrame({
            "risk_score": np.round(proba, 4),
            "at_risk": proba >= self.threshold,
            "risk_level": [risk_level(p, self.threshold) for p in proba],
        }, index=X.index)
        if explain:
            out["top_reasons"] = self.explainer.reasons(X, k=k)
        return out
