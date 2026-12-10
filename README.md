# EarlyAlert - predicting at-risk online learners by week 8

[![CI](https://github.com/BARATH-1001/Student_Early_Alert_Report/actions/workflows/ci.yml/badge.svg)](https://github.com/BARATH-1001/Student_Early_Alert_Report/actions/workflows/ci.yml)

Online courses lose a large share of learners, and by the time a learner fails, it is too late
to help. **EarlyAlert flags learners likely to fail or withdraw using only their first 8 weeks
of activity** (about 80% of the course is still ahead), explains *why* for each learner, and
gives mentors a prioritised call list.

> **Live demo:** _add your Streamlit Cloud / Hugging Face link here_

| | |
|---|---|
| **Data** | [OULAD](https://analyse.kmi.open.ac.uk/open_dataset) - 32,593 learners, 22 course presentations, 10M+ click events |
| **Task** | Binary classification: at-risk (Fail / Withdrawn) vs. on track |
| **Models** | Logistic Regression (baseline) vs. LightGBM (champion chosen on validation) |
| **Key metric** | Recall >= 80% on at-risk learners, then best precision; PR-AUC to compare models |
| **Serving** | FastAPI (`/predict` with SHAP reasons), Streamlit mentor dashboard, Docker |
| **MLOps** | pandera data validation, MLflow tracking, PSI drift monitoring, fairness check, GitHub Actions CI |

## Results (test = most recent semester, 2014J, never seen during training or tuning)

Test set: **8,879 learners** from the newest semester, never used for training or tuning.

| Model | Accuracy (0.5 thr) | ROC-AUC | PR-AUC | Recall @ deployed thr | Precision |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 76.2% | 0.822 | 0.776 | 79.0% | 60.4% |
| **LightGBM (champion)** | 75.4% | **0.823** | **0.778** | **80.6%** | 59.3% |

- At the deployed threshold the model **catches 81% of at-risk learners**: 82% of eventual
  fails and 78% of eventual withdrawals. Only 14% of Distinction learners are flagged.
- The threshold is set on purpose to catch more learners at the cost of precision. An extra
  mentor call is cheap; a missed dropout is not.
- **Honest finding:** LightGBM barely beats the baseline, and tuning added only +0.002 PR-AUC.
  The limit is how much signal exists early in a course, not the algorithm. The biggest lever
  is *when* you predict:

| Predict at | week 2 | week 4 | week 6 | **week 8** | week 12 | week 16 |
|---|---|---|---|---|---|---|
| ROC-AUC | 0.73 | 0.77 | 0.79 | **0.82** | 0.83 | 0.87 |

Week 8 was chosen as the best balance of accuracy vs. time left to intervene
(`python -m earlyalert cutoffs`).

![Trade-off](reports/figures/cutoff_tradeoff.png)
![PR curve](reports/figures/pr_curve.png) ![SHAP](reports/figures/shap_importance.png)

### Key EDA insights (26,522 enrolments still active at week 8)
1. **42%** end up failing or withdrawing, so classes are only mildly imbalanced.
2. Learners **inactive for 14+ days** at week 8 are at risk **79%** of the time, vs. 35% for active ones.
3. **Missing even one assessment** raises the at-risk rate from 33% to **64%**.
4. Median clicks by week 8: Distinction 601, Pass 440, Withdrawn 281, Fail 193.
5. Prior education matters: 58% at risk with no formal qualifications vs. 26% for postgraduates.
   The fairness check tracks whether the model treats these groups differently.
6. Repeat attempts are a warning sign: 59% at risk vs. 40% for first-timers.

## The ML lifecycle in this repo

```
 OULAD CSVs ─► validate (pandera) ─► features @ day 56 ─► validate ─► train LR + LightGBM
                                                                         │ (MLflow)
   drift report (PSI) ◄─ new cohort        champion + threshold on val ◄─┘
          │                                          │
          └──► retrain if drift            model.joblib + model card + fairness
                                                     │
                                      FastAPI /predict  ·  Streamlit dashboard  ·  Docker
```

| Stage | Where | What to say in an interview |
|---|---|---|
| 1. Problem framing | this README | Business metric (learners retained) → ML metric (recall on at-risk). A missed at-risk learner costs more than an extra mentor call. |
| 2. Ingestion | `data/download.py`, `data/load.py` | Reads 10M click rows with compact dtypes (int16/int32) so it fits in laptop memory. |
| 3. Validation | `data/validate.py` | pandera schemas on raw tables *and* on features; fails loudly with every problem listed. |
| 4. EDA | `notebooks/01_eda.ipynb` | Engagement, weekly fade-out, missed assessments and demographics vs. outcome. |
| 5. Features | `features.py` | 47 features using **only data before day 56**: clicks per week, engagement trend, days since last login, submissions, scores, lateness, and **percentile rank within the class** (modules differ a lot in what "normal" looks like). Leakage is guarded by a unit test. |
| 6. Splitting | `configs/config.yaml` | **Time-based by semester**: train on 2013B/2013J/2014B (20% held out for validation), test on 2014J. The first attempt missed that module CCC only starts in 2014B; the drift report caught it (module PSI 1.8). |
| 7. Modelling | `models.py`, `train.py`, `experiments.py` | Baseline first; LightGBM must beat it. Class weighting for imbalance. Random hyper-parameter search, plus a prediction-day experiment. |
| 8. Evaluation | `evaluate.py` | Threshold picked on validation for recall >= 80%; test is only for reporting. PR curve, confusion matrix, Brier score. |
| 9. Explainability | `explain.py` | SHAP per learner → "Days since last activity: 15; Missed assessments: 1". |
| 10. Fairness | `reports/fairness.csv` | Recall per gender / age / disability / education group, so gaps are visible. |
| 11. Deployment | `api.py`, `app/dashboard.py`, `Dockerfile` | REST API with input checks, mentor dashboard, container. |
| 12. Monitoring | `monitoring.py` | PSI + KS test per feature and on the risk score; recommends retraining when drift is significant. |
| 13. CI | `.github/workflows/ci.yml` | Lint + 13 tests run the *whole* pipeline on synthetic OULAD-format data in seconds. |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt   # runtime only: requirements.txt

streamlit run app/dashboard.py  # works immediately: the trained model is in the repo
```

To rebuild everything from raw data:

```bash
python -m earlyalert download   # ~45 MB zip from the Open University / UCI
python -m earlyalert all        # validate -> features -> train -> evaluate -> drift
python -m earlyalert cutoffs    # accuracy vs. prediction-week experiment
```

No time to download? `python -m earlyalert synthetic` then
`python -m earlyalert all --raw-dir data/synthetic` runs everything on fake data in seconds.

Other commands:

```bash
streamlit run app/dashboard.py                 # mentor dashboard
uvicorn earlyalert.api:app --reload            # API docs at http://127.0.0.1:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare experiment runs
pytest -q                                      # tests
```

Docker (after training):

```bash
docker build -t earlyalert .
docker run -p 8000:8000 earlyalert
```

### Example API call

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d @examples/request.json
```

```json
[{"student_id": "609242", "risk_score": 0.9887, "at_risk": true, "risk_level": "High",
  "top_reasons": ["Assessment submission rate - rank in class (0-1): 0.03",
                  "Days since last activity: 41",
                  "Active days on the platform - rank in class (0-1): 0.03"]}]
```

## Project structure

```
configs/config.yaml        all settings: cutoff day, split, target recall, hyper-parameters
src/earlyalert/
  data/download.py         ingest OULAD
  data/load.py             typed loading
  data/validate.py         pandera schemas
  data/synthetic.py        fake OULAD-format data for tests/CI
  features.py              leakage-safe feature engineering
  models.py                baseline + LightGBM pipelines
  train.py                 training, champion selection, model card, fairness
  evaluate.py              threshold selection, metrics, plots
  explain.py               SHAP reasons per learner
  predict.py               RiskModel wrapper used by API and dashboard
  monitoring.py            PSI / KS drift report
  api.py                   FastAPI service
  cli.py                   one command per lifecycle stage
app/dashboard.py           Streamlit mentor dashboard
notebooks/01_eda.ipynb     exploratory analysis
tests/                     unit + integration tests (incl. leakage test)
```

## Limitations and next steps

- One UK university's distance-learning data; other platforms need retraining.
- Train one model per checkpoint (weeks 4, 8, 12) so risk scores update every month.
- Hyper-parameter search with Optuna, probability calibration, and an uplift study:
  do flagged learners who get a call actually do better?

## Dataset licence

Kuzilek J., Hlosta M., Zdrahal Z. *Open University Learning Analytics dataset.*
Sci. Data 4:170171 (2017). CC-BY 4.0.
