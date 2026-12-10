"""Stage 4/5 - Train baseline vs. challenger, pick a champion, evaluate, save artefacts."""

from __future__ import annotations

import json
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from earlyalert import __version__
from earlyalert.evaluate import choose_threshold, compute_metrics, plot_confusion, plot_pr_curves
from earlyalert.features import feature_columns
from earlyalert.models import make_lightgbm, make_logistic
from earlyalert.predict import RiskModel

FAIRNESS_SLICES = ["gender", "age_band", "disability", "highest_education"]


def split_by_presentation(df: pd.DataFrame, split_cfg: dict, seed: int = 42
                          ) -> dict[str, pd.DataFrame]:
    """Test = future semester(s). Val = explicit semesters, or a stratified slice of train."""
    past = df[df["code_presentation"].isin(split_cfg["train"])]
    test = df[df["code_presentation"].isin(split_cfg["test"])]
    if "val" in split_cfg:
        train, val = past, df[df["code_presentation"].isin(split_cfg["val"])]
    else:
        strata = past["code_module"].astype(str) + "_" + past["target"].astype(str)
        train, val = train_test_split(past, test_size=split_cfg.get("val_fraction", 0.2),
                                      stratify=strata, random_state=seed)
    parts = {"train": train, "val": val, "test": test}
    for k, part in parts.items():
        if part.empty:
            raise ValueError(f"Split '{k}' is empty - check `split` in config.yaml")
    return parts


def _mlflow_run(cfg: dict, name: str):
    if not cfg.get("mlflow", {}).get("enabled", False):
        return nullcontext(None)
    import mlflow

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    return mlflow.start_run(run_name=name)


def _log(run, params=None, metrics=None, artifacts=()):
    if run is None:
        return
    import mlflow

    if params:
        mlflow.log_params(params)
    if metrics:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    for a in artifacts:
        try:
            mlflow.log_artifact(str(a))
        except OSError as exc:  # e.g. Windows MAX_PATH; artefacts are also saved locally
            print(f"WARNING: could not log {a} to MLflow: {exc}")


def fairness_table(test: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Recall/precision per demographic group: does the model miss some groups more?"""
    rows = []
    df = test.assign(pred=scored["at_risk"].astype(int).values)
    for col in FAIRNESS_SLICES:
        for group, g in df.groupby(col, dropna=False):
            pos = g["target"] == 1
            flagged = g["pred"] == 1
            rows.append({
                "attribute": col, "group": "missing" if pd.isna(group) else group, "n": len(g),
                "at_risk_rate": round(pos.mean(), 3),
                "recall": round((flagged & pos).sum() / max(pos.sum(), 1), 3),
                "precision": round((flagged & pos).sum() / max(flagged.sum(), 1), 3),
            })
    return pd.DataFrame(rows)


def train(df: pd.DataFrame, cfg: dict, model_path: Path, reports_dir: Path) -> dict:
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    cat, num = feature_columns(df)
    parts = split_by_presentation(df, cfg["split"], cfg["model"]["random_state"])
    tr, va, te = parts["train"], parts["val"], parts["test"]
    print(f"Rows  train={len(tr):,}  val={len(va):,}  test={len(te):,}")

    mcfg = cfg["model"]
    seed = mcfg["random_state"]
    candidates = {
        "logistic_regression": make_logistic(cat, num, seed),
        "lightgbm": make_lightgbm(cat, num, mcfg["lgbm"], seed),
    }

    results, test_curves = {}, {}
    for name, pipe in candidates.items():
        fit_kwargs = {"clf__categorical_feature": cat} if name == "lightgbm" else {}
        pipe.fit(tr[cat + num], tr["target"], **fit_kwargs)

        p_val = pipe.predict_proba(va[cat + num])[:, 1]
        thr = choose_threshold(va["target"], p_val, mcfg["target_recall"])
        p_test = pipe.predict_proba(te[cat + num])[:, 1]
        val_m = compute_metrics(va["target"], p_val, thr)
        test_m = compute_metrics(te["target"], p_test, thr)
        results[name] = {"pipeline": pipe, "threshold": thr, "val": val_m, "test": test_m}
        test_curves[name] = (te["target"].values, p_test)
        print(f"{name:20s} val PR-AUC={val_m['pr_auc']:.3f}  test PR-AUC={test_m['pr_auc']:.3f}  "
              f"ROC-AUC={test_m['roc_auc']:.3f}  acc={test_m['accuracy']:.3f}  "
              f"test recall={test_m['recall']:.3f}  precision={test_m['precision']:.3f}")

        with _mlflow_run(cfg, name) as run:
            params = {"model": name, "cutoff_day": cfg["features"]["cutoff_day"],
                      "target_recall": mcfg["target_recall"], "n_features": len(cat + num)}
            if name == "lightgbm":
                params.update(mcfg["lgbm"])
            _log(run, params,
                 {**{f"val_{k}": v for k, v in val_m.items()},
                  **{f"test_{k}": v for k, v in test_m.items()}})

    # Champion = best validation PR-AUC. The test set is only used to *report*, never to choose.
    champion = max(results, key=lambda n: results[n]["val"]["pr_auc"])
    best = results[champion]
    print(f"Champion: {champion}")

    bundle = {
        "pipeline": best["pipeline"],
        "threshold": best["threshold"],
        "cat": cat,
        "num": num,
        "model_name": champion,
        "metrics": {"val": best["val"], "test": best["test"]},
        "baseline_metrics": {n: r["test"] for n, r in results.items()},
        "cutoff_day": cfg["features"]["cutoff_day"],
        "split": cfg["split"],
        "background": tr[cat + num].sample(min(500, len(tr)), random_state=seed),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": __version__,
    }
    joblib.dump(bundle, model_path)

    # ---- artefacts for the report / dashboard ----
    model = RiskModel(bundle)
    scored = model.score(te, explain=True)
    preds = pd.concat([te.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
    preds["top_reasons"] = preds["top_reasons"].map(" | ".join)
    preds.to_parquet(reports_dir / "test_predictions.parquet", index=False)

    fair = fairness_table(te.reset_index(drop=True), scored.reset_index(drop=True))
    fair.to_csv(reports_dir / "fairness.csv", index=False)

    figs = [
        plot_pr_curves(test_curves, fig_dir / "pr_curve.png", te["target"].mean()),
        plot_confusion(best["test"], fig_dir / "confusion_matrix.png"),
        model.explainer.summary_plot(te, fig_dir / "shap_importance.png"),
    ]
    metrics = {"champion": champion, "threshold": best["threshold"],
               "models": {n: {"val": r["val"], "test": r["test"]} for n, r in results.items()}}
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    card = write_model_card(bundle, results, fair, len(tr), len(va), len(te),
                            reports_dir / "model_card.md")

    with _mlflow_run(cfg, f"champion-{champion}") as run:
        _log(run, {"champion": champion, "threshold": round(best["threshold"], 4)},
             {f"test_{k}": v for k, v in best["test"].items()},
             [*figs, card, model_path, reports_dir / "fairness.csv"])
    print(f"Saved model to {model_path} and reports to {reports_dir}")
    return metrics


def write_model_card(bundle, results, fair, n_tr, n_va, n_te, path: Path) -> Path:
    t = bundle["metrics"]["test"]
    rows = "\n".join(
        f"| {n} | {r['test']['accuracy']:.3f} | {r['test']['roc_auc']:.3f} | {r['test']['pr_auc']:.3f} | "
        f"{r['test']['recall']:.3f} | {r['test']['precision']:.3f} | {r['test']['f2']:.3f} |"
        for n, r in results.items()
    )
    gaps = fair.groupby("attribute")["recall"].agg(lambda s: s.max() - s.min()).round(3)
    gap_lines = "\n".join(f"- {a}: max recall gap between groups = {g}" for a, g in gaps.items())
    text = f"""# Model card - EarlyAlert at-risk learner classifier

**Version** {bundle['version']} | **Trained** {bundle['trained_at']} | **Champion** `{bundle['model_name']}`

## Intended use
Flag learners who are likely to **fail or withdraw**, using only data available by
**day {bundle['cutoff_day']}** of a course, so mentors can intervene early.
Decision support for humans, not an automated decision about any learner.

## Data
Open University Learning Analytics Dataset (OULAD, CC-BY 4.0).
Time-based split by course presentation - train `{bundle['split']['train']}` ({n_tr:,} rows),
validation `{bundle['split'].get('val', f"{bundle['split'].get('val_fraction')} of train")}`
({n_va:,}), test `{bundle['split']['test']}` ({n_te:,}).
Learners who had already unregistered by the cutoff are excluded.

## Decision threshold
`{bundle['threshold']:.3f}`, chosen on validation data as the highest threshold that keeps
recall >= target (missing an at-risk learner is costlier than an extra check-in).

## Test results (unseen, most recent presentation)
| Model | Accuracy | ROC-AUC | PR-AUC | Recall | Precision | F2 |
|---|---|---|---|---|---|---|
{rows}

Champion confusion at threshold: TP={t['tp']}, FP={t['fp']}, FN={t['fn']}, TN={t['tn']}
(flags {t['flag_rate']:.1%} of learners; base at-risk rate {t['base_rate']:.1%}).

## Fairness check (recall by group, test set)
{gap_lines}

Full table: `reports/fairness.csv`. Large gaps should be investigated before deployment.

## Limitations
- Trained on one UK distance-learning university; behaviour on other platforms will differ - retrain.
- Demographic features (age, deprivation, disability) can encode bias; they are kept so the
  fairness impact is measurable, and can be dropped via config if the gap is unacceptable.
- Probabilities reflect the class-balanced training; use rankings/thresholds, not raw percentages.
"""
    path.write_text(text, encoding="utf-8")
    return path
