"""Stage 5 - Evaluation: business-driven threshold, metrics and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true, proba, target_recall: float) -> float:
    """Highest threshold that still catches `target_recall` of at-risk learners.

    Missing an at-risk student (false negative) costs far more than a mentor
    making one extra check-in call (false positive), so we fix recall first and
    take the best precision we can get at that recall.
    """
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        return float(thresholds.min())
    return float(thresholds[ok[-1]])


def compute_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float((y_pred == np.asarray(y_true)).mean()),
        # accuracy at the neutral 0.5 threshold (model is class-balanced) for comparison
        "accuracy_at_0.5": float(((np.asarray(proba) >= 0.5) == np.asarray(y_true)).mean()),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "brier": brier_score_loss(y_true, proba),
        "flag_rate": float(y_pred.mean()),
        "base_rate": float(np.mean(y_true)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "threshold": float(threshold),
    }


def plot_pr_curves(curves: dict[str, tuple], out: Path, base_rate: float) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(base_rate, ls="--", c="grey", label=f"random ({base_rate:.2f})")
    ax.set(xlabel="Recall (share of at-risk learners caught)", ylabel="Precision",
           title="Precision-Recall on test presentation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_confusion(m: dict, out: Path) -> Path:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["On track", "At risk"])
    ax.set_yticks([0, 1], ["On track", "At risk"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Test confusion (thr={m['threshold']:.2f})")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
