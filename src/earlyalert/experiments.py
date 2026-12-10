"""Experiment: how early can we predict? Accuracy vs. prediction day (cutoff).

    python -m earlyalert cutoffs

Earlier warnings give mentors more time to help, but the model has seen less behaviour.
This produces the trade-off curve used to pick the deployment cutoff.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from earlyalert.evaluate import choose_threshold, compute_metrics
from earlyalert.features import build_features, feature_columns
from earlyalert.models import make_lightgbm
from earlyalert.train import split_by_presentation


def cutoff_experiment(raw: dict, cfg: dict, cutoffs: list[int], reports_dir: Path) -> pd.DataFrame:
    rows = []
    for day in cutoffs:
        df = build_features(raw, day)
        cat, num = feature_columns(df)
        parts = split_by_presentation(df, cfg["split"], cfg["model"]["random_state"])
        tr, va, te = parts["train"], parts["val"], parts["test"]
        pipe = make_lightgbm(cat, num, cfg["model"]["lgbm"], cfg["model"]["random_state"])
        pipe.fit(tr[cat + num], tr["target"], clf__categorical_feature=cat)
        thr = choose_threshold(va["target"], pipe.predict_proba(va[cat + num])[:, 1],
                               cfg["model"]["target_recall"])
        m = compute_metrics(te["target"], pipe.predict_proba(te[cat + num])[:, 1], thr)
        rows.append({"cutoff_day": day, "week": day // 7, "learners": len(te), **m})
        print(f"day {day:3d}: ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} "
              f"acc={m['accuracy']:.3f} recall={m['recall']:.3f} precision={m['precision']:.3f}")

    res = pd.DataFrame(rows)
    reports_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(reports_dir / "cutoff_experiment.csv", index=False)
    (reports_dir / "cutoff_experiment.json").write_text(json.dumps(rows, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for col, label in [("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy"), ("precision", "Precision"),
                       ("recall", "Recall")]:
        ax.plot(res["week"], res[col], marker="o", label=label)
    ax.set(xlabel="Week of course when prediction is made", ylabel="Score (test semester)",
           title="Earlier warning vs. accuracy", ylim=(0.5, 1.0))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "figures" / "cutoff_tradeoff.png", dpi=120)
    plt.close(fig)
    return res
