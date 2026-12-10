"""Stage 7 - Monitoring: detect data drift between training data and a new cohort.

Uses the Population Stability Index (PSI), the standard drift metric in
credit-risk and industry ML monitoring:
  PSI < 0.10  -> stable
  0.10-0.25   -> moderate shift, investigate
  PSI > 0.25  -> significant shift, consider retraining
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = ref.dropna().astype(float), cur.dropna().astype(float)
    if ref.empty or cur.empty:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    r = ref.fillna("missing").value_counts(normalize=True)
    c = cur.fillna("missing").value_counts(normalize=True)
    idx = r.index.union(c.index)
    r = r.reindex(idx, fill_value=0).clip(lower=EPS)
    c = c.reindex(idx, fill_value=0).clip(lower=EPS)
    return float(np.sum((c - r) * np.log(c / r)))


def status(psi: float) -> str:
    if np.isnan(psi):
        return "n/a"
    return "stable" if psi < 0.10 else "moderate" if psi < 0.25 else "DRIFT"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                 cat: list[str], num: list[str]) -> pd.DataFrame:
    rows = []
    for f in cat:
        rows.append({"feature": f, "type": "categorical",
                     "psi": psi_categorical(reference[f], current[f]), "ks_pvalue": np.nan})
    for f in num:
        r, c = reference[f].dropna(), current[f].dropna()
        p = ks_2samp(r, c).pvalue if len(r) and len(c) else np.nan
        rows.append({"feature": f, "type": "numeric",
                     "psi": psi_numeric(reference[f], current[f]), "ks_pvalue": p})
    rep = pd.DataFrame(rows)
    rep["status"] = rep["psi"].map(status)
    return rep.sort_values("psi", ascending=False).reset_index(drop=True)


def write_drift_report(rep: pd.DataFrame, out_dir: Path, score_psi: float | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_drift = int((rep["status"] == "DRIFT").sum())
    n_mod = int((rep["status"] == "moderate").sum())
    retrain = n_drift >= 3 or (score_psi is not None and score_psi >= 0.25)
    summary = {
        "features_checked": len(rep), "drifted": n_drift, "moderate": n_mod,
        "prediction_psi": score_psi, "retrain_recommended": bool(retrain),
    }
    (out_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "# Data drift report", "",
        f"- Features checked: **{len(rep)}**",
        f"- Significant drift (PSI > 0.25): **{n_drift}**",
        f"- Moderate drift (0.10-0.25): **{n_mod}**",
    ]
    if score_psi is not None:
        lines.append(f"- Prediction (risk score) PSI: **{score_psi:.3f}** ({status(score_psi)})")
    lines += [f"- **Retraining recommended: {'YES' if retrain else 'no'}**", "",
              rep.round(4).to_markdown(index=False) if _has_tabulate() else rep.round(4).to_string()]
    path = out_dir / "drift_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
