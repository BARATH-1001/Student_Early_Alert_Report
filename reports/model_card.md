# Model card - EarlyAlert at-risk learner classifier

**Version** 0.1.0 | **Trained** 2026-12-10T06:59:34+00:00 | **Champion** `lightgbm`

## Intended use
Flag learners who are likely to **fail or withdraw**, using only data available by
**day 56** of a course, so mentors can intervene early.
Decision support for humans, not an automated decision about any learner.

## Data
Open University Learning Analytics Dataset (OULAD, CC-BY 4.0).
Time-based split by course presentation - train `['2013B', '2013J', '2014B']` (14,114 rows),
validation `0.2 of train`
(3,529), test `['2014J']` (8,879).
Learners who had already unregistered by the cutoff are excluded.

## Decision threshold
`0.377`, chosen on validation data as the highest threshold that keeps
recall >= target (missing an at-risk learner is costlier than an extra check-in).

## Test results (unseen, most recent presentation)
| Model | Accuracy | ROC-AUC | PR-AUC | Recall | Precision | F2 |
|---|---|---|---|---|---|---|
| logistic_regression | 0.720 | 0.822 | 0.776 | 0.790 | 0.604 | 0.745 |
| lightgbm | 0.712 | 0.823 | 0.778 | 0.806 | 0.593 | 0.752 |

Champion confusion at threshold: TP=2757, FP=1892, FN=665, TN=3565
(flags 52.4% of learners; base at-risk rate 38.5%).

## Fairness check (recall by group, test set)
- age_band: max recall gap between groups = 0.182
- disability: max recall gap between groups = 0.054
- gender: max recall gap between groups = 0.033
- highest_education: max recall gap between groups = 0.254

Full table: `reports/fairness.csv`. Large gaps should be investigated before deployment.

## Limitations
- Trained on one UK distance-learning university; behaviour on other platforms will differ - retrain.
- Demographic features (age, deprivation, disability) can encode bias; they are kept so the
  fairness impact is measurable, and can be dropped via config if the gap is unacceptable.
- Probabilities reflect the class-balanced training; use rankings/thresholds, not raw percentages.
