"""Stage 3 - Feature engineering.

Every feature is computed using ONLY data available before `cutoff_day`
(day 0 = course start). This is what makes the prediction honest: in real
life a mentor at day 28 cannot see clicks from day 60.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ID_COLS = ["code_module", "code_presentation", "id_student"]
AT_RISK_RESULTS = ["Withdrawn", "Fail"]
ACTIVITY_TYPES = ["oucontent", "forumng", "quiz", "resource", "subpage", "homepage", "url"]

CATEGORICAL = [
    "code_module", "gender", "region", "highest_education", "imd_band", "age_band", "disability",
]

# Human-readable names, used for explanations shown to mentors.
FRIENDLY_NAMES = {
    "total_clicks": "Total clicks so far",
    "active_days": "Active days on the platform",
    "days_since_last_active": "Days since last activity",
    "pre_start_clicks": "Clicks before the course started",
    "clicks_vs_cohort": "Clicks vs. classmates (1 = median)",
    "click_trend": "Weekly engagement trend",
    "n_sites": "Distinct learning materials opened",
    "n_due": "Assessments due so far",
    "n_submitted": "Assessments submitted",
    "n_missed": "Missed assessments",
    "submission_rate": "Assessment submission rate",
    "mean_score": "Average assessment score",
    "weighted_score": "Weight-adjusted score",
    "mean_submit_delay": "Average days submitted late (negative = early)",
    "n_late": "Late submissions",
    "date_registration": "Registration day (negative = before start)",
    "num_of_prev_attempts": "Previous attempts at this module",
    "studied_credits": "Credits studied this semester",
    "highest_education": "Highest education",
    "imd_band": "Deprivation band (IMD)",
    "age_band": "Age band",
    "disability": "Declared disability",
    "gender": "Gender",
    "region": "Region",
    "code_module": "Module",
}


def friendly(name: str) -> str:
    if name.endswith("_pct"):
        return f"{friendly(name.removesuffix('_pct'))} - rank in class (0-1)"
    if name == "last_week_vs_own_avg":
        return "Last week's activity vs. own average"
    if name.startswith("clicks_w"):
        return f"Clicks in week {int(name.removeprefix('clicks_w')) + 1}"
    if name.startswith("clicks_") and name.removeprefix("clicks_") in ACTIVITY_TYPES:
        return f"Clicks on {name.removeprefix('clicks_')}"
    return FRIENDLY_NAMES.get(name, name)


def _vle_features(raw: dict[str, pd.DataFrame], cutoff_day: int) -> pd.DataFrame:
    svle = raw["studentVle"]
    svle = svle[svle["date"] < cutoff_day].copy()
    for c in ("code_module", "code_presentation"):
        svle[c] = svle[c].astype(str)
    svle = svle.merge(raw["vle"][["id_site", "activity_type"]], on="id_site", how="left")

    g = svle.groupby(ID_COLS)
    agg = g.agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
        last_active_day=("date", "max"),
        n_sites=("id_site", "nunique"),
    )
    agg["pre_start_clicks"] = svle[svle["date"] < 0].groupby(ID_COLS)["sum_click"].sum()

    # Weekly clicks (week 0 = days 0-6). Pre-start activity is kept separately above.
    n_weeks = int(np.ceil(cutoff_day / 7))
    in_course = svle[svle["date"] >= 0].assign(week=lambda d: d["date"] // 7)
    weekly = in_course.pivot_table(index=ID_COLS, columns="week", values="sum_click",
                                   aggfunc="sum", fill_value=0)
    weekly = weekly.reindex(columns=range(n_weeks), fill_value=0)
    weekly.columns = [f"clicks_w{w}" for w in weekly.columns]

    # Engagement trend = slope of log-clicks across weeks (negative = fading away).
    y = np.log1p(weekly.to_numpy(dtype=float))
    x = np.arange(n_weeks) - (n_weeks - 1) / 2
    slope = (y * x).sum(axis=1) / max((x**2).sum(), 1e-9)
    trend = pd.Series(slope, index=weekly.index, name="click_trend")

    by_type = svle.pivot_table(index=ID_COLS, columns="activity_type", values="sum_click",
                               aggfunc="sum", fill_value=0)
    by_type = by_type.reindex(columns=ACTIVITY_TYPES, fill_value=0)
    by_type.columns = [f"clicks_{c}" for c in by_type.columns]

    return agg.join([weekly, trend, by_type], how="left")


def _assessment_features(raw: dict[str, pd.DataFrame], cutoff_day: int) -> pd.DataFrame:
    ass = raw["assessments"]
    due = ass[(ass["assessment_type"] != "Exam") & (ass["date"] < cutoff_day)]
    n_due = due.groupby(["code_module", "code_presentation"]).size().rename("n_due")

    sa = raw["studentAssessment"]
    sa = sa[sa["date_submitted"] < cutoff_day]  # a submission after the cutoff is not known yet
    sa = sa.merge(due[["id_assessment", "code_module", "code_presentation", "date", "weight"]],
                  on="id_assessment", how="inner")
    sa["delay"] = sa["date_submitted"] - sa["date"]
    sa["w_score"] = sa["score"] * sa["weight"]

    g = sa.groupby(ID_COLS)
    feats = g.agg(
        n_submitted=("id_assessment", "nunique"),
        mean_score=("score", "mean"),
        mean_submit_delay=("delay", "mean"),
        n_late=("delay", lambda d: int((d > 0).sum())),
        _w_score=("w_score", "sum"),
        _weight=("weight", "sum"),
    )
    feats["weighted_score"] = feats["_w_score"] / feats["_weight"].replace(0, np.nan)
    return feats.drop(columns=["_w_score", "_weight"]), n_due


def build_features(raw: dict[str, pd.DataFrame], cutoff_day: int = 28) -> pd.DataFrame:
    """One row per (module, presentation, student) still enrolled at `cutoff_day`."""
    base = raw["studentInfo"].merge(raw["studentRegistration"], on=ID_COLS, how="left")

    # Students who already unregistered before the cutoff have left: nothing to predict.
    gone = base["date_unregistration"].notna() & (base["date_unregistration"] <= cutoff_day)
    base = base.loc[~gone].copy()
    base["target"] = base["final_result"].isin(AT_RISK_RESULTS).astype(int)

    vle = _vle_features(raw, cutoff_day)
    ass, n_due = _assessment_features(raw, cutoff_day)

    df = (base.set_index(ID_COLS)
          .join(vle, how="left")
          .join(ass, how="left")
          .reset_index())
    df = df.merge(n_due.reset_index(), on=["code_module", "code_presentation"], how="left")

    click_cols = [c for c in df.columns if c.startswith("clicks_")] + [
        "total_clicks", "active_days", "n_sites", "pre_start_clicks", "click_trend",
    ]
    df[click_cols] = df[click_cols].fillna(0)
    df["n_due"] = df["n_due"].fillna(0).astype(int)
    df["n_submitted"] = df["n_submitted"].fillna(0).astype(int)
    df["n_late"] = df["n_late"].fillna(0).astype(int)
    df["n_missed"] = (df["n_due"] - df["n_submitted"]).clip(lower=0)
    df["submission_rate"] = np.where(df["n_due"] > 0,
                                     df["n_submitted"] / df["n_due"].replace(0, 1), np.nan)
    # Never active -> treat as inactive since 30 days before the course started.
    df["days_since_last_active"] = cutoff_day - df["last_active_day"].fillna(-30)
    # Relative engagement: a module with heavy content naturally gets more clicks.
    cohort_median = df.groupby(["code_module", "code_presentation"])["total_clicks"] \
        .transform("median").replace(0, 1)
    df["clicks_vs_cohort"] = df["total_clicks"] / cohort_median

    # Percentile rank within the same course run (0 = lowest, 1 = highest). Modules differ a lot
    # in how many clicks / what scores are "normal"; ranks make learners comparable across them.
    last_week = f"clicks_w{int(np.ceil(cutoff_day / 7)) - 1}"
    cohort = df.groupby(["code_module", "code_presentation"])
    for col in ["total_clicks", "active_days", "n_sites", last_week, "mean_score",
                "submission_rate"]:
        df[f"{col}_pct"] = cohort[col].rank(pct=True)
    # Is the learner fading? Last week's clicks vs. their own average of earlier weeks.
    week_cols = [f"clicks_w{w}" for w in range(int(np.ceil(cutoff_day / 7)))]
    earlier = df[week_cols[:-1]].mean(axis=1)
    df["last_week_vs_own_avg"] = (df[last_week] + 1) / (earlier + 1)

    df = df.drop(columns=["last_active_day", "date_unregistration"])
    for c in CATEGORICAL:
        df[c] = df[c].astype("object").where(df[c].notna(), None)
    return df


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (categorical, numeric) model input columns."""
    excluded = {"code_presentation", "id_student", "final_result", "target"}
    numeric = [c for c in df.columns
               if c not in excluded and c not in CATEGORICAL
               and pd.api.types.is_numeric_dtype(df[c])]
    return list(CATEGORICAL), numeric
