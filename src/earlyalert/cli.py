"""Command-line entry point for every lifecycle stage.

    python -m earlyalert download     # 1. ingest real OULAD data
    python -m earlyalert synthetic    #    (or) generate small fake data for a quick run
    python -m earlyalert features     # 2-3. validate raw data, engineer + validate features
    python -m earlyalert train        # 4-5. train, compare, evaluate, explain, save model
    python -m earlyalert drift        # 7. monitor drift: training data vs. newest cohort
    python -m earlyalert all          # features -> train -> drift
"""

from __future__ import annotations

import argparse

import pandas as pd

from earlyalert.config import load_config, resolve


def cmd_download(cfg, args):
    from earlyalert.data.download import download_oulad

    download_oulad(resolve(cfg["data"]["raw_dir"]), cfg["data"]["urls"], force=args.force)


def cmd_synthetic(cfg, args):
    from earlyalert.data.synthetic import make_synthetic_oulad

    make_synthetic_oulad(resolve("data/synthetic"), n_per_presentation=args.n)


def cmd_features(cfg, args):
    from earlyalert.data.load import load_raw
    from earlyalert.data.validate import validate_features, validate_raw
    from earlyalert.features import build_features

    raw_dir = resolve(args.raw_dir or cfg["data"]["raw_dir"])
    print(f"Loading raw tables from {raw_dir} ...")
    raw = load_raw(raw_dir)
    validate_raw(raw)
    df = build_features(raw, cfg["features"]["cutoff_day"])
    validate_features(df)
    out = resolve(cfg["data"]["processed_dir"]) / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows x {df.shape[1]} cols to {out}")


def _features(cfg) -> pd.DataFrame:
    return pd.read_parquet(resolve(cfg["data"]["processed_dir"]) / "features.parquet")


def cmd_train(cfg, args):
    from earlyalert.train import train

    if args.no_mlflow:
        cfg["mlflow"]["enabled"] = False
    train(_features(cfg), cfg, resolve(cfg["paths"]["model"]), resolve(cfg["paths"]["reports"]))


def cmd_drift(cfg, args):
    from earlyalert.monitoring import drift_report, psi_numeric, write_drift_report
    from earlyalert.predict import RiskModel

    df = _features(cfg)
    model = RiskModel.load(resolve(cfg["paths"]["model"]))
    ref = df[df["code_presentation"].isin(cfg["split"]["train"])]
    cur = pd.read_parquet(args.current) if args.current else \
        df[df["code_presentation"].isin(cfg["split"]["test"])]
    rep = drift_report(ref, cur, model.cat, model.num)
    score_psi = psi_numeric(model.score(ref, explain=False)["risk_score"],
                            model.score(cur, explain=False)["risk_score"])
    path = write_drift_report(rep, resolve(cfg["paths"]["reports"]), score_psi)
    print(rep.head(10).to_string(index=False))
    print(f"Drift report written to {path}")


def cmd_cutoffs(cfg, args):
    from earlyalert.data.load import load_raw
    from earlyalert.experiments import cutoff_experiment

    raw = load_raw(resolve(args.raw_dir or cfg["data"]["raw_dir"]))
    cutoff_experiment(raw, cfg, [int(d) for d in args.days.split(",")],
                      resolve(cfg["paths"]["reports"]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="earlyalert", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="path to config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download").add_argument("--force", action="store_true")
    sub.add_parser("synthetic").add_argument("--n", type=int, default=300,
                                             help="students per module-presentation")
    sub.add_parser("features").add_argument("--raw-dir", help="override raw data folder")
    sub.add_parser("train").add_argument("--no-mlflow", action="store_true")
    sub.add_parser("drift").add_argument("--current", help="parquet of a new cohort's features")
    p_cut = sub.add_parser("cutoffs", help="accuracy vs. prediction day experiment")
    p_cut.add_argument("--days", default="14,28,42,56,84,112")
    p_cut.add_argument("--raw-dir")
    p_all = sub.add_parser("all")
    p_all.add_argument("--raw-dir")
    p_all.add_argument("--no-mlflow", action="store_true")
    p_all.add_argument("--current")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "all":
        cmd_features(cfg, args)
        cmd_train(cfg, args)
        cmd_drift(cfg, args)
    else:
        globals()[f"cmd_{args.cmd}"](cfg, args)


if __name__ == "__main__":
    main()
