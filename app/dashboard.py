"""EarlyAlert mentor dashboard: who needs a check-in this week, and why.

    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from earlyalert.config import load_config, resolve
from earlyalert.explain import describe
from earlyalert.features import friendly
from earlyalert.predict import RiskModel

st.set_page_config(page_title="EarlyAlert | Mentor Dashboard", page_icon="🎓", layout="wide")

# ------------------------------------------------------------------ themes
# Each theme sets Streamlit's own colours (tables, inputs) and the custom design tokens.
THEMES = {
    "Light": {
        "streamlit": {"base": "light", "primaryColor": "#4F46E5", "backgroundColor": "#F5F7FB",
                      "secondaryBackgroundColor": "#FFFFFF", "textColor": "#1E293B"},
        "bg": "#F5F7FB", "surface": "#FFFFFF", "surface2": "#F8FAFF", "ink": "#1E293B",
        "muted": "#64748B", "border": "#E2E8F0", "primary": "#4F46E5", "primary_ink": "#3730A3",
        "primary_soft": "#EEF2FF", "accent": "#7C3AED", "sidebar": "#0F172A",
        "sidebar_ink": "#E2E8F0", "hero": "linear-gradient(120deg,#3730A3 0%,#4F46E5 55%,#7C3AED 100%)",
        "hero_sub": "#E0E7FF", "shadow": "0 1px 3px rgba(15,23,42,.06)",
        "hero_shadow": "0 10px 30px rgba(79,70,229,.25)",
        "risk": {"High": "#E5484D", "Medium": "#F59E0B", "Low": "#10B981"},
        "risk_bg": {"High": "#FDECEC", "Medium": "#FEF3C7", "Low": "#D1FAE5"},
        "plot_template": "plotly_white", "grid": "#EEF2F7", "neutral": "#94A3B8",
        "seq": ["#C7D2FE", "#3730A3"], "gauge_bg": "#F1F5F9",
        "gauge_ok": "#ECFDF5", "gauge_bad": "#FEF2F2",
    },
    "Dark": {
        "streamlit": {"base": "dark", "primaryColor": "#818CF8", "backgroundColor": "#0B1120",
                      "secondaryBackgroundColor": "#131C2E", "textColor": "#E2E8F0"},
        "bg": "#0B1120", "surface": "#131C2E", "surface2": "#182338", "ink": "#E2E8F0",
        "muted": "#94A3B8", "border": "#22304A", "primary": "#818CF8", "primary_ink": "#C7D2FE",
        "primary_soft": "#1E2A4A", "accent": "#A78BFA", "sidebar": "#070B16",
        "sidebar_ink": "#CBD5E1", "hero": "linear-gradient(120deg,#1E1B4B 0%,#3730A3 55%,#6D28D9 100%)",
        "hero_sub": "#C7D2FE", "shadow": "0 1px 3px rgba(0,0,0,.4)",
        "hero_shadow": "0 10px 30px rgba(0,0,0,.45)",
        "risk": {"High": "#F87171", "Medium": "#FBBF24", "Low": "#34D399"},
        "risk_bg": {"High": "rgba(248,113,113,.16)", "Medium": "rgba(251,191,36,.16)",
                    "Low": "rgba(52,211,153,.16)"},
        "plot_template": "plotly_dark", "grid": "#1E293B", "neutral": "#64748B",
        "seq": ["#312E81", "#A5B4FC"], "gauge_bg": "#1E293B",
        "gauge_ok": "rgba(52,211,153,.12)", "gauge_bad": "rgba(248,113,113,.12)",
    },
}

st.session_state.setdefault("theme", "Light")
if st.session_state.theme not in THEMES:  # segmented control can be cleared
    st.session_state.theme = st.session_state.get("applied_theme", "Light")
T = THEMES[st.session_state.theme]
# Streamlit's own theme lives in its runtime config; apply it and rerun once on change so the
# browser receives the new colours. (Config is per-process: fine for a single-user dashboard.)
# Only write options that actually differ: on Streamlit Cloud every config write makes the
# browser reload, so writing them on each run would reload the page forever.
for key, value in T["streamlit"].items():
    if st._config.get_option(f"theme.{key}") != value:
        st._config.set_option(f"theme.{key}", value)
if st.session_state.get("applied_theme") != st.session_state.theme:
    st.session_state.applied_theme = st.session_state.theme
    st.rerun()

RISK, RISK_BG = T["risk"], T["risk_bg"]
MODEL_NAMES = {"lightgbm": "LightGBM", "logistic_regression": "Logistic Regression"}
NO_BAR = {"displayModeBar": False}

st.markdown(f"""
<style>
  :root {{
    --bg:{T['bg']}; --surface:{T['surface']}; --surface2:{T['surface2']}; --ink:{T['ink']};
    --muted:{T['muted']}; --border:{T['border']}; --primary:{T['primary']};
    --primary-ink:{T['primary_ink']}; --primary-soft:{T['primary_soft']};
    --shadow:{T['shadow']};
  }}
  .block-container {{padding-top:1.6rem; padding-bottom:2rem; max-width:1400px;}}
  #MainMenu, footer {{visibility:hidden;}}
  .hero {{background:{T['hero']}; border-radius:18px; padding:26px 32px; color:white;
    margin-bottom:22px; box-shadow:{T['hero_shadow']};}}
  .hero h1 {{color:white; font-size:1.9rem; margin:0 0 4px 0; font-weight:750; padding:0;}}
  .hero p {{color:{T['hero_sub']}; margin:0; font-size:.98rem;}}
  .chip {{display:inline-block; background:rgba(255,255,255,.14); color:white;
    border:1px solid rgba(255,255,255,.26); padding:4px 12px; border-radius:999px;
    font-size:.78rem; margin:12px 8px 0 0; font-weight:600;}}
  .kpi {{background:var(--surface); border:1px solid var(--border); border-radius:16px;
    padding:18px 20px; box-shadow:var(--shadow); height:100%; position:relative; overflow:hidden;}}
  .kpi:before {{content:""; position:absolute; left:0; top:0; bottom:0; width:5px;
    background:var(--accent);}}
  .kpi .label {{color:var(--muted); font-size:.8rem; font-weight:600; text-transform:uppercase;
    letter-spacing:.04em; padding-right:34px; word-break:normal; overflow-wrap:normal;}}
  @media (max-width: 1200px) {{
    .kpi .icon {{display:none;}}
    .kpi .label {{padding-right:0; font-size:.72rem;}}
    .kpi .value {{font-size:1.6rem;}}
    .kpi {{padding:14px 14px;}}
  }}
  .kpi .value {{color:var(--ink); font-size:2rem; font-weight:800; line-height:1.15; margin-top:6px;}}
  .kpi .sub {{color:var(--muted); font-size:.82rem; margin-top:4px;}}
  .kpi .icon {{position:absolute; right:16px; top:14px; font-size:1.6rem;}}
  .card-title {{font-size:1.1rem; font-weight:750; color:var(--ink); margin:0 0 6px 0;}}
  .badge {{display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700;
    font-size:.8rem; margin-top:4px;}}
  .stat {{display:flex; justify-content:space-between; gap:10px; padding:9px 0;
    border-bottom:1px dashed var(--border); font-size:.92rem;}}
  .stat:last-child {{border-bottom:none;}}
  .stat span:first-child {{color:var(--muted);}}
  .stat span:last-child {{color:var(--ink); font-weight:700; text-align:right;}}
  .action {{background:var(--surface2); border:1px solid var(--border);
    border-left:4px solid var(--primary); border-radius:12px; padding:12px 14px; margin-bottom:10px;}}
  .action b {{color:var(--primary-ink);}}
  .action div {{color:var(--muted); font-size:.86rem; margin-top:3px;}}
  .section-title {{font-size:1.15rem; font-weight:750; color:var(--ink); margin:6px 0 2px 0;}}
  .section-sub {{color:var(--muted); font-size:.88rem; margin-bottom:12px;}}
  [data-testid="stVerticalBlockBorderWrapper"] {{background:var(--surface);
    border-radius:16px !important; border-color:var(--border) !important; box-shadow:var(--shadow);}}
  [data-testid="stSidebar"] {{background:{T['sidebar']};}}
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
  [data-testid="stSidebar"] label, [data-testid="stSidebar"] .stCaption {{color:{T['sidebar_ink']};}}
  [data-testid="stSidebar"] [data-baseweb="tag"] {{background:{T['primary']};}}
  [data-testid="stSidebar"] [data-testid="stButtonGroup"] button {{
    background:rgba(255,255,255,.06) !important; color:{T['sidebar_ink']} !important;
    border-color:rgba(255,255,255,.18) !important;}}
  [data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"] {{
    background:{T['primary']} !important; border-color:{T['primary']} !important;}}
  [data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"] * {{
    color:white !important; font-weight:700;}}
  .stTabs [data-baseweb="tab-list"] {{gap:6px; background:var(--surface); padding:6px;
    border-radius:14px; border:1px solid var(--border);}}
  .stTabs [data-baseweb="tab"] {{height:42px; border-radius:10px; padding:0 18px; font-weight:600;}}
  .stTabs [aria-selected="true"] {{background:var(--primary-soft); color:var(--primary-ink);}}
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{display:none;}}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub, icon, accent):
    col.markdown(f'<div class="kpi" style="--accent:{accent}"><div class="icon">{icon}</div>'
                 f'<div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def badge(level: str) -> str:
    return (f'<span class="badge" style="background:{RISK_BG[level]};color:{RISK[level]}">'
            f'● {level} risk</span>')


def style_fig(fig, height=320, title=None):
    fig.update_layout(
        template=T["plot_template"], height=height, title=title, title_font_size=15,
        margin={"l": 10, "r": 10, "t": 46 if title else 20, "b": 10},
        font={"color": T["ink"], "size": 12}, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    fig.update_xaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    fig.update_yaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    return fig


def top_legend(fig):
    fig.update_layout(legend={"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"})
    return fig


# Turn the reason for a flag into something a mentor can actually do.
ACTIONS = [
    (("Days since last activity", "Active days", "Last week", "Weekly engagement"),
     "📞 Re-engagement call", "Learner has gone quiet. A short personal call works better than email."),
    (("submission", "Missed assessments", "Assessments submitted"),
     "📝 Assessment support", "Agree a catch-up plan or deadline extension for the missed work."),
    (("score",), "🎯 Tutoring session", "Low marks so far. Book a 1:1 on the weakest topic."),
    (("Clicks", "materials"), "📚 Study plan",
     "Share a week-by-week study guide and the key materials."),
    (("Previous attempts",), "🔁 Repeat-learner check-in",
     "Ask what went wrong last time and adjust the plan."),
]


def suggested_actions(reasons: list[str], k: int = 3) -> list[tuple[str, str, str]]:
    out, seen = [], set()
    for r in reasons:
        for keys, title, text in ACTIONS:
            if title not in seen and any(key.lower() in r.lower() for key in keys):
                out.append((title, text, r))
                seen.add(title)
                break
    return out[:k] or [("💬 General check-in", "Ask how the course is going and offer help.", "")]


# Missing values mean "no data yet", not zero: say which case it is instead of leaving a blank.
NO_WORK_DUE, NOTHING_SUBMITTED, NOT_GRADED = "No work due yet", "Nothing submitted", "Not graded yet"


def work_label(n_submitted, n_due) -> str:
    n_submitted, n_due = int(n_submitted), int(n_due)
    if n_due == 0:
        return NO_WORK_DUE
    return f"{n_submitted} of {n_due} ({n_submitted / n_due:.0%})"


def score_label(score, n_submitted, n_due, suffix: str = "") -> str:
    if int(n_due) == 0:
        return NO_WORK_DUE
    if int(n_submitted) == 0:
        return NOTHING_SUBMITTED
    return NOT_GRADED if pd.isna(score) else f"{score:.0f}{suffix}"


# ------------------------------------------------------------------ data
cfg = load_config()
REPORTS = resolve(cfg["paths"]["reports"])


@st.cache_resource
def get_model() -> RiskModel:
    return RiskModel.load(resolve(cfg["paths"]["model"]))


@st.cache_data
def get_predictions() -> pd.DataFrame:
    df = pd.read_parquet(REPORTS / "test_predictions.parquet")
    df["id_student"] = df["id_student"].astype(str)
    return df


@st.cache_data
def global_importance(_model: RiskModel, df: pd.DataFrame) -> pd.Series:
    sample = df.sample(min(2000, len(df)), random_state=0)
    contrib = _model.explainer.contributions(_model.prepare(sample))
    return contrib.abs().mean().sort_values(ascending=False)


try:
    model, preds = get_model(), get_predictions()
except FileNotFoundError:
    st.error("No trained model found. Run `python -m earlyalert all` first.")
    st.stop()

bundle = model.bundle
metrics = bundle["metrics"]["test"]
cutoff = bundle["cutoff_day"]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🎓 EarlyAlert")
    st.caption("At-risk learner early-warning system")
    st.segmented_control("Appearance", ["Light", "Dark"], key="theme", width="stretch",
                         format_func=lambda t: "☀️ Light" if t == "Light" else "🌙 Dark")
    st.divider()
    search = st.text_input("🔎 Find a learner", placeholder="Student ID, e.g. 609242")
    modules = st.multiselect("📘 Module", sorted(preds["code_module"].unique()),
                             placeholder="All modules")
    levels = st.multiselect("⚠️ Risk level", ["High", "Medium", "Low"],
                            default=["High", "Medium"], placeholder="All levels")
    inactive = st.slider("💤 Inactive for at least (days)", 0, int(cutoff), 0)
    st.divider()
    show_outcome = st.toggle("Show actual outcome", value=False,
                             help="This is a past semester, so real results are known. "
                                  "Use it to sanity-check the model.")
    with st.expander("ℹ️ How to use"):
        st.markdown(
            "1. Start with **Priority list**: highest risk first.\n"
            "2. Open **Learner profile** to see *why* and what to do.\n"
            "3. Use **Cohort insights** to spot struggling modules.\n"
            "4. **Model health** shows accuracy, fairness and drift."
        )

view = preds
if modules:
    view = view[view["code_module"].isin(modules)]
if levels:
    view = view[view["risk_level"].isin(levels)]
if inactive:
    view = view[view["days_since_last_active"] >= inactive]
if search.strip():
    view = preds[preds["id_student"].str.contains(search.strip(), regex=False)]
view = view.sort_values("risk_score", ascending=False)

# ------------------------------------------------------------------ header + KPIs
st.markdown(f"""
<div class="hero">
  <h1>Learners who need a check-in</h1>
  <p>Risk of failing or withdrawing, predicted from the first {cutoff // 7} weeks of activity,
     with the reasons behind every flag.</p>
  <span class="chip">📅 Cohort {", ".join(cfg["split"]["test"])}</span>
  <span class="chip">⏱️ Data up to day {cutoff}</span>
  <span class="chip">🤖 {MODEL_NAMES.get(bundle["model_name"], bundle["model_name"])}</span>
  <span class="chip">🎯 Catches {metrics["recall"]:.0%} of at-risk learners</span>
</div>
""", unsafe_allow_html=True)

n_high = int((preds["risk_level"] == "High").sum())
n_flag = int(preds["at_risk"].sum())
quiet = int(((preds["days_since_last_active"] >= 14) & preds["at_risk"]).sum())
k1, k2, k3, k4 = st.columns(4)
kpi(k1, "Learners in cohort", f"{len(preds):,}", f"{preds['code_module'].nunique()} modules",
    "👥", T["primary"])
kpi(k2, "Flagged at risk", f"{n_flag:,}", f"{n_flag / len(preds):.0%} of the cohort", "⚠️",
    RISK["Medium"])
kpi(k3, "High risk", f"{n_high:,}", "contact this week", "🚨", RISK["High"])
kpi(k4, "Gone quiet (14+ days)", f"{quiet:,}", "flagged & inactive 2+ weeks", "💤", "#38BDF8")
st.write("")

tab_list, tab_profile, tab_cohort, tab_model = st.tabs(
    ["🎯  Priority list", "👤  Learner profile", "📊  Cohort insights", "🩺  Model health"])

# ------------------------------------------------------------------ priority list
with tab_list:
    left, right = st.columns([3, 1])
    left.markdown(f'<div class="section-title">Priority list</div>'
                  f'<div class="section-sub">{len(view):,} learners match your filters, '
                  f'highest risk first.</div>', unsafe_allow_html=True)
    table = view.assign(
        level=view["risk_level"].map({"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low"}),
        submitted=[work_label(s, d) for s, d in zip(view["n_submitted"], view["n_due"])],
        avg_score=[score_label(m, s, d) for m, s, d in
                   zip(view["mean_score"], view["n_submitted"], view["n_due"])],
    )
    cols = ["id_student", "code_module", "risk_score", "level", "top_reasons",
            "days_since_last_active", "submitted", "avg_score"]
    if show_outcome:
        cols.append("final_result")
    right.download_button("⬇️ Download call list", table[cols].to_csv(index=False),
                          "earlyalert_call_list.csv", width="stretch")
    st.dataframe(
        table[cols], hide_index=True, width="stretch", height=520,
        column_config={
            "id_student": st.column_config.TextColumn("Learner"),
            "code_module": st.column_config.TextColumn("Module", width="small"),
            "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0,
                                                          max_value=1, format="%.2f"),
            "level": st.column_config.TextColumn("Level", width="small"),
            "top_reasons": st.column_config.TextColumn("Why flagged", width="large"),
            "days_since_last_active": st.column_config.NumberColumn("Days inactive",
                                                                    format="%d"),
            "submitted": st.column_config.TextColumn(
                "Work submitted", help="Assessments submitted out of those due by week 8"),
            "avg_score": st.column_config.TextColumn(
                "Avg score", help="Average mark (out of 100) on submitted assessments"),
            "final_result": st.column_config.TextColumn("Actual outcome"),
        },
    )

# ------------------------------------------------------------------ learner profile
with tab_profile:
    options = view["id_student"].tolist()
    if not options:
        st.info("No learners match the filters. Clear a filter in the sidebar.")
    else:
        level_of = dict(zip(view["id_student"], view["risk_level"]))
        sid = st.selectbox("Choose a learner (sorted by risk)", options,
                           format_func=lambda s: f"{s}  ·  {level_of[s]} risk")
        row = view[view["id_student"] == sid].head(1)
        r = row.iloc[0]
        color = RISK[r["risk_level"]]
        c1, c2, c3 = st.columns([1.05, 1.25, 1.2])

        with c1, st.container(border=True):
            st.markdown(f'<div class="card-title">Learner {sid}</div>{badge(r["risk_level"])}',
                        unsafe_allow_html=True)
            thr = model.threshold * 100
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=round(r["risk_score"] * 100, 1),
                number={"suffix": "%", "font": {"size": 38, "color": color}},
                gauge={"axis": {"range": [0, 100], "tickvals": [0, 50, 100],
                                "tickcolor": T["muted"], "tickfont": {"color": T["muted"]}},
                       "bar": {"color": color, "thickness": .3},
                       "bgcolor": T["gauge_bg"], "borderwidth": 0,
                       "steps": [{"range": [0, thr], "color": T["gauge_ok"]},
                                 {"range": [thr, 100], "color": T["gauge_bad"]}],
                       "threshold": {"line": {"color": T["ink"], "width": 3}, "thickness": .85,
                                     "value": thr}}))
            gauge.update_layout(height=190, margin={"l": 25, "r": 25, "t": 15, "b": 0},
                                paper_bgcolor="rgba(0,0,0,0)", font={"color": T["ink"]})
            st.plotly_chart(gauge, width="stretch", config=NO_BAR)
            st.caption(f"Risk score · marker line = alert threshold ({thr:.0f}%)")
            outcome = (f'<div class="stat"><span>Actual outcome</span>'
                       f'<span>{r["final_result"]}</span></div>') if show_outcome else ""
            st.markdown(
                f'<div class="stat"><span>Module</span><span>{r["code_module"]}</span></div>'
                f'<div class="stat"><span>Age band</span><span>{r["age_band"]}</span></div>'
                f'<div class="stat"><span>Education</span><span>{r["highest_education"]}</span></div>'
                f'<div class="stat"><span>Previous attempts</span>'
                f'<span>{int(r["num_of_prev_attempts"])}</span></div>{outcome}',
                unsafe_allow_html=True)

        with c2, st.container(border=True):
            score = score_label(r["mean_score"], r["n_submitted"], r["n_due"], " / 100")
            st.markdown(
                '<div class="card-title">📈 Activity snapshot</div>'
                f'<div class="stat"><span>Days since last login</span>'
                f'<span>{int(r["days_since_last_active"])}</span></div>'
                f'<div class="stat"><span>Active days so far</span>'
                f'<span>{int(r["active_days"])} of {cutoff}</span></div>'
                f'<div class="stat"><span>Clicks vs. class median</span>'
                f'<span>{r["clicks_vs_cohort"]:.1f}×</span></div>'
                f'<div class="stat"><span>Assessments submitted</span>'
                f'<span>{work_label(r["n_submitted"], r["n_due"])}</span></div>'
                f'<div class="stat"><span>Average score</span><span>{score}</span></div>',
                unsafe_allow_html=True)
            weeks = [c for c in model.num if c.startswith("clicks_w") and c[8:].isdigit()]
            wk = pd.DataFrame({"Week": [f"W{i + 1}" for i in range(len(weeks))],
                               "This learner": [r[w] for w in weeks],
                               "Class median": [preds[w].median() for w in weeks]})
            fig = px.line(wk, x="Week", y=["This learner", "Class median"], markers=True,
                          color_discrete_map={"This learner": color,
                                              "Class median": T["neutral"]},
                          labels={"value": "Clicks", "variable": ""})
            st.plotly_chart(top_legend(style_fig(fig, 240, "Weekly clicks vs. classmates")),
                            width="stretch", config=NO_BAR)

        with c3, st.container(border=True):
            st.markdown('<div class="card-title">✅ Recommended actions</div>',
                        unsafe_allow_html=True)
            reasons = r["top_reasons"].split(" | ") if r["top_reasons"] else []
            for title, text, why in suggested_actions(reasons):
                why_html = f"<div>Because: {why}</div>" if why else ""
                st.markdown(f'<div class="action"><b>{title}</b><div>{text}</div>{why_html}</div>',
                            unsafe_allow_html=True)

        with st.container(border=True):
            contrib = model.explainer.contributions(model.prepare(row)).iloc[0]
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(10)
            chart = pd.DataFrame({
                "feature": [describe(f, r[f]) for f in top.index], "impact": top.values,
                "Effect": ["Raises risk" if v > 0 else "Lowers risk" for v in top.values]})
            fig = px.bar(chart[::-1], x="impact", y="feature", color="Effect", orientation="h",
                         color_discrete_map={"Raises risk": RISK["High"],
                                             "Lowers risk": RISK["Low"]},
                         labels={"impact": "Impact on risk (SHAP)", "feature": ""})
            st.plotly_chart(top_legend(style_fig(fig, 400, "What is driving this prediction")),
                            width="stretch", config=NO_BAR)

# ------------------------------------------------------------------ cohort insights
with tab_cohort:
    st.markdown('<div class="section-title">Cohort insights</div>'
                '<div class="section-sub">Where is risk concentrated? Uses the whole cohort.'
                '</div>', unsafe_allow_html=True)
    a, b = st.columns([1, 1.6])
    counts = preds["risk_level"].value_counts().reindex(["High", "Medium", "Low"]).reset_index()
    counts.columns = ["Level", "Learners"]
    donut = px.pie(counts, names="Level", values="Learners", hole=.62, color="Level",
                   color_discrete_map=RISK)
    donut.update_traces(textinfo="percent+label", textfont_size=13, sort=False,
                        marker={"line": {"color": T["surface"], "width": 3}})
    donut.update_layout(showlegend=False, annotations=[{
        "text": f"<b>{len(preds):,}</b><br>learners", "showarrow": False, "font_size": 15}])
    with a.container(border=True):
        st.plotly_chart(style_fig(donut, 340, "Risk levels"), width="stretch", config=NO_BAR)

    by_mod = preds.groupby(["code_module", "risk_level"]).size().reset_index(name="Learners")
    bar = px.bar(by_mod, x="code_module", y="Learners", color="risk_level",
                 color_discrete_map=RISK,
                 category_orders={"risk_level": ["High", "Medium", "Low"]},
                 labels={"code_module": "Module", "risk_level": "Level"})
    with b.container(border=True):
        st.plotly_chart(top_legend(style_fig(bar, 340, "Risk mix by module")),
                        width="stretch", config=NO_BAR)

    c, d = st.columns(2)
    hist = px.histogram(preds, x="risk_score", nbins=40, color_discrete_sequence=[T["primary"]],
                        labels={"risk_score": "Risk score"})
    hist.add_vline(x=model.threshold, line_dash="dash", line_color=RISK["High"],
                   annotation_text=f"Alert threshold {model.threshold:.2f}",
                   annotation_position="top right", annotation_font_color=T["ink"])
    hist.update_layout(yaxis_title="Learners", bargap=.05)
    with c.container(border=True):
        st.plotly_chart(style_fig(hist, 320, "Distribution of risk scores"), width="stretch",
                        config=NO_BAR)

    rate = preds.groupby("code_module")["at_risk"].mean().reset_index().sort_values("at_risk")
    hbar = px.bar(rate, x="at_risk", y="code_module", orientation="h", text_auto=".0%",
                  color="at_risk", color_continuous_scale=T["seq"],
                  labels={"at_risk": "Share flagged", "code_module": "Module"})
    hbar.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%")
    hbar.update_traces(textfont_color=T["ink"], textposition="outside")
    with d.container(border=True):
        st.plotly_chart(style_fig(hbar, 320, "Share of learners flagged, by module"),
                        width="stretch", config=NO_BAR)

# ------------------------------------------------------------------ model health
with tab_model:
    st.markdown('<div class="section-title">Model health</div>'
                f'<div class="section-sub">Evaluated on {len(preds):,} learners from a semester '
                f'the model never saw. Trained {bundle["trained_at"][:10]}.</div>',
                unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    kpi(m1, "Accuracy", f"{metrics.get('accuracy_at_0.5', metrics['accuracy']):.1%}",
        "at neutral 0.5 threshold", "✔️", T["primary"])
    kpi(m2, "ROC-AUC", f"{metrics['roc_auc']:.3f}", "ranking quality (1.0 = perfect)", "📈",
        T["accent"])
    kpi(m3, "Recall", f"{metrics['recall']:.1%}", "of at-risk learners caught", "🎯", RISK["Low"])
    kpi(m4, "Precision", f"{metrics['precision']:.1%}", "of flags are truly at risk", "🔍",
        RISK["Medium"])
    st.write("")

    g1, g2 = st.columns(2)
    cut_file = REPORTS / "cutoff_experiment.csv"
    if cut_file.exists():
        cut = pd.read_csv(cut_file)
        long = cut.melt(id_vars="week", value_vars=["roc_auc", "accuracy", "recall", "precision"],
                        var_name="Metric", value_name="Score")
        long["Metric"] = long["Metric"].map({"roc_auc": "ROC-AUC", "accuracy": "Accuracy",
                                             "recall": "Recall", "precision": "Precision"})
        fig = px.line(long, x="week", y="Score", color="Metric", markers=True,
                      color_discrete_sequence=[T["primary"], T["accent"], RISK["Low"],
                                               RISK["Medium"]],
                      labels={"week": "Week of course when prediction is made"})
        fig.add_vline(x=cutoff // 7, line_dash="dot", line_color=T["muted"],
                      annotation_text="deployed", annotation_font_color=T["muted"])
        fig.update_yaxes(range=[0.5, 1.0], tickformat=".0%")
        with g1.container(border=True):
            st.plotly_chart(top_legend(style_fig(fig, 340, "Earlier warning vs. accuracy")),
                            width="stretch", config=NO_BAR)

    imp = global_importance(model, preds).head(12)
    fig = px.bar(x=imp.values[::-1], y=[friendly(f) for f in imp.index[::-1]], orientation="h",
                 color=imp.values[::-1], color_continuous_scale=T["seq"],
                 labels={"x": "Mean |SHAP| (impact on risk)", "y": ""})
    fig.update_layout(coloraxis_showscale=False)
    with g2.container(border=True):
        st.plotly_chart(style_fig(fig, 340, "What drives risk across all learners"),
                        width="stretch", config=NO_BAR)

    g3, g4 = st.columns(2)
    prec, rec, _ = precision_recall_curve(preds["target"], preds["risk_score"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"Model (AP {metrics['pr_auc']:.2f})",
                             line={"color": T["primary"], "width": 3}, fill="tozeroy",
                             fillcolor="rgba(129,140,248,.12)"))
    fig.add_hline(y=metrics["base_rate"], line_dash="dash", line_color=T["neutral"],
                  annotation_text=f"Random guess ({metrics['base_rate']:.0%})",
                  annotation_font_color=T["muted"])
    fig.add_trace(go.Scatter(x=[metrics["recall"]], y=[metrics["precision"]], mode="markers",
                             name="Deployed threshold",
                             marker={"size": 13, "color": RISK["High"],
                                     "line": {"color": T["surface"], "width": 2}}))
    fig.update_layout(xaxis_title="Recall (share of at-risk learners caught)",
                      yaxis_title="Precision", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    with g3.container(border=True):
        st.plotly_chart(top_legend(style_fig(fig, 340, "Precision vs. recall")),
                        width="stretch", config=NO_BAR)

    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    labels = [["Correctly cleared", "False alarm"], ["Missed", "Correctly flagged"]]
    text = [[f"<b>{cm[i, j]:,}</b><br>{labels[i][j]}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=cm, x=["Predicted on track", "Predicted at risk"], y=["Actually on track",
                                                                "Actually at risk"],
        text=text, texttemplate="%{text}", textfont={"size": 14}, showscale=False,
        colorscale=[[0, T["primary_soft"]], [1, T["primary"]]], xgap=4, ygap=4))
    fig.update_yaxes(autorange="reversed")
    with g4.container(border=True):
        st.plotly_chart(style_fig(fig, 340, "Confusion matrix (test semester)"),
                        width="stretch", config=NO_BAR)

    f1, f2 = st.columns([1.4, 1])
    fair = REPORTS / "fairness.csv"
    if fair.exists():
        with f1.container(border=True):
            st.markdown('<div class="card-title">⚖️ Fairness: does the model catch every group '
                        'equally?</div>', unsafe_allow_html=True)
            st.dataframe(pd.read_csv(fair), hide_index=True, width="stretch", height=300,
                         column_config={
                             "recall": st.column_config.ProgressColumn(
                                 "Recall", min_value=0, max_value=1, format="percent"),
                             "at_risk_rate": st.column_config.NumberColumn(
                                 "At-risk rate", format="percent"),
                             "precision": st.column_config.NumberColumn(
                                 "Precision", format="percent")})
    drift = REPORTS / "drift_summary.json"
    if drift.exists():
        s = json.loads(drift.read_text())
        with f2.container(border=True):
            st.markdown('<div class="card-title">🌊 Data drift: training data vs. this cohort</div>'
                        f'<div class="stat"><span>Features checked</span>'
                        f'<span>{s["features_checked"]}</span></div>'
                        f'<div class="stat"><span>Significant drift</span><span>{s["drifted"]}</span></div>'
                        f'<div class="stat"><span>Moderate drift</span><span>{s["moderate"]}</span></div>'
                        f'<div class="stat"><span>Risk-score drift (PSI)</span>'
                        f'<span>{(s["prediction_psi"] or 0):.3f}</span></div>',
                        unsafe_allow_html=True)
            if s["retrain_recommended"]:
                st.warning("Some inputs have shifted. Retraining is recommended; "
                           "see reports/drift_report.md.")
            else:
                st.success("Stable. No retraining needed.")
