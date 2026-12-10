"""Explainability: per-student reasons from SHAP values.

A risk score alone is not actionable. A mentor needs to know *why*:
"no login for 12 days and 2 missed assessments" tells them what to talk about.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# shap notes that LightGBM binary output is in log-odds - that is what we want.
warnings.filterwarnings("ignore", message="LightGBM binary classifier", category=UserWarning)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from earlyalert.features import friendly


class RiskExplainer:
    def __init__(self, pipeline: Pipeline, cat: list[str], num: list[str],
                 background: pd.DataFrame | None = None):
        self.prep, self.model = pipeline[:-1], pipeline[-1]
        self.cat, self.num = cat, num
        self.inputs = cat + num
        out_names = list(self.prep.get_feature_names_out())
        self.groups = [self._source(n) for n in out_names]

        if isinstance(self.model, LGBMClassifier):
            self.explainer = shap.TreeExplainer(self.model)
        else:  # linear baseline
            bg = self._transform(background.sample(min(500, len(background)), random_state=0))
            self.explainer = shap.LinearExplainer(self.model, bg)

    def _source(self, out_name: str) -> str:
        """Map a transformed column (e.g. 'cat__gender_M') back to its input feature."""
        name = out_name.split("__", 1)[-1].removeprefix("missingindicator_")
        if name in self.inputs:
            return name
        matches = [c for c in self.cat if name.startswith(c + "_")]
        return max(matches, key=len) if matches else name

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.prep.transform(X[self.inputs]), dtype=float)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP value per input feature (log-odds; positive = raises risk)."""
        Xt = self.prep.transform(X[self.inputs])
        sv = self.explainer.shap_values(Xt if isinstance(self.model, LGBMClassifier)
                                        else np.asarray(Xt, dtype=float))
        if isinstance(sv, list):  # older shap: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        per_output = pd.DataFrame(sv, columns=self.groups, index=X.index)
        return per_output.T.groupby(level=0).sum().T[self.inputs]

    def reasons(self, X: pd.DataFrame, k: int = 3) -> list[list[str]]:
        contrib = self.contributions(X)
        out = []
        for idx, row in contrib.iterrows():
            top = row[row > 0].sort_values(ascending=False).head(k)
            out.append([describe(f, X.at[idx, f]) for f in top.index])
        return out

    def summary_plot(self, X: pd.DataFrame, out: Path, max_rows: int = 2000) -> Path:
        X = X.sample(min(max_rows, len(X)), random_state=0)
        contrib = self.contributions(X)
        importance = contrib.abs().mean().sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh([friendly(f) for f in importance.index], importance.values, color="#3b6fb6")
        ax.set(xlabel="Mean |SHAP value| (impact on risk, log-odds)",
               title="What drives at-risk predictions")
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)
        return out


_NO_SUBMISSION = {"mean_score", "weighted_score", "mean_submit_delay"}


def describe(feature: str, value) -> str:
    missing = value is None or (isinstance(value, float) and np.isnan(value))
    if missing and feature in _NO_SUBMISSION:
        return f"{friendly(feature)}: no assessment submitted yet"
    return f"{friendly(feature)}: {_fmt(value)}"


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
        return f"{int(v)}"
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}"
    return str(v)
