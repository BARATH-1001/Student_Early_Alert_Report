# Data drift report

- Features checked: **47**
- Significant drift (PSI > 0.25): **4**
- Moderate drift (0.10-0.25): **7**
- Prediction (risk score) PSI: **0.009** (stable)
- **Retraining recommended: YES**

                   feature         type     psi  ks_pvalue    status
0      submission_rate_pct      numeric  3.5291     0.0000     DRIFT
1                    n_due      numeric  2.7129     0.0000     DRIFT
2              n_submitted      numeric  0.7924     0.0000     DRIFT
3              clicks_quiz      numeric  0.2947     0.0000     DRIFT
4          submission_rate      numeric  0.2054     0.0000  moderate
5              code_module  categorical  0.2003        NaN  moderate
6         clicks_oucontent      numeric  0.1847     0.0000  moderate
7               clicks_url      numeric  0.1538     0.0000  moderate
8               mean_score      numeric  0.1499     0.0000  moderate
9                 n_missed      numeric  0.1444     0.0000  moderate
10                 n_sites      numeric  0.1101     0.0000  moderate
11       mean_submit_delay      numeric  0.0894     0.0000    stable
12          weighted_score      numeric  0.0809     0.0000    stable
13          clicks_subpage      numeric  0.0762     0.0000    stable
14          clicks_forumng      numeric  0.0686     0.0000    stable
15           clicks_w7_pct      numeric  0.0455     0.0000    stable
16    last_week_vs_own_avg      numeric  0.0289     0.0000    stable
17         clicks_homepage      numeric  0.0281     0.0000    stable
18       date_registration      numeric  0.0252     0.0000    stable
19               clicks_w6      numeric  0.0229     0.0000    stable
20             click_trend      numeric  0.0224     0.0000    stable
21            total_clicks      numeric  0.0215     0.0000    stable
22                  region  categorical  0.0209        NaN    stable
23               clicks_w7      numeric  0.0187     0.0000    stable
24             active_days      numeric  0.0176     0.0001    stable
25         clicks_resource      numeric  0.0165     0.0000    stable
26  days_since_last_active      numeric  0.0146     0.0001    stable
27               clicks_w3      numeric  0.0116     0.0000    stable
28               clicks_w2      numeric  0.0114     0.0000    stable
29       highest_education  categorical  0.0105        NaN    stable
30                  gender  categorical  0.0074        NaN    stable
31               clicks_w5      numeric  0.0070     0.0000    stable
32               clicks_w4      numeric  0.0062     0.0000    stable
33         active_days_pct      numeric  0.0059     0.1732    stable
34          mean_score_pct      numeric  0.0050     0.0433    stable
35         studied_credits      numeric  0.0049     0.0084    stable
36                imd_band  categorical  0.0035        NaN    stable
37        clicks_vs_cohort      numeric  0.0035     0.1282    stable
38                age_band  categorical  0.0026        NaN    stable
39             n_sites_pct      numeric  0.0026     0.1923    stable
40               clicks_w1      numeric  0.0026     0.5359    stable
41               clicks_w0      numeric  0.0021     0.0948    stable
42                  n_late      numeric  0.0020     0.0000    stable
43        pre_start_clicks      numeric  0.0020     0.0006    stable
44    num_of_prev_attempts      numeric  0.0018     0.1903    stable
45              disability  categorical  0.0001        NaN    stable
46        total_clicks_pct      numeric  0.0000     0.9957    stable