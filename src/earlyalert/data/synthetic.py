"""Generate a small synthetic dataset in the exact OULAD format.

Used by tests and CI so the whole pipeline can run in seconds without the
real 450 MB dataset. The numbers are made up; never report them as results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MODULES = ["AAA", "BBB", "CCC", "DDD"]
PRESENTATIONS = ["2013B", "2013J", "2014B", "2014J"]
REGIONS = ["East Anglian Region", "Scotland", "London Region", "Wales", "North Region",
           "South Region", "West Midlands Region", "Yorkshire Region", "Ireland"]
EDUCATION = {
    "No Formal quals": 0.6,
    "Lower Than A Level": 0.3,
    "A Level or Equivalent": 0.0,
    "HE Qualification": -0.2,
    "Post Graduate Qualification": -0.4,
}
IMD = ["0-10%", "10-20", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%",
       "80-90%", "90-100%"]
ACTIVITIES = ["oucontent", "forumng", "quiz", "resource", "subpage", "homepage", "url"]
FIRST_DAY, LAST_DAY = -10, 120


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_synthetic_oulad(out_dir: Path, n_per_presentation: int = 300, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    courses, assessments, vle, info, reg, s_ass, s_vle = [], [], [], [], [], [], []
    next_student, next_site, next_assessment = 10_000, 1, 1

    for module in MODULES:
        sites = np.arange(next_site, next_site + 20)
        next_site += 20
        site_types = rng.choice(ACTIVITIES, size=len(sites))
        vle.append(pd.DataFrame({
            "id_site": sites, "code_module": module, "code_presentation": PRESENTATIONS[0],
            "activity_type": site_types, "week_from": np.nan, "week_to": np.nan,
        }))

        for p in PRESENTATIONS:
            length = int(rng.integers(240, 270))
            courses.append({"code_module": module, "code_presentation": p,
                            "module_presentation_length": length})

            # --- assessments ---
            a_dates = [19, 26, 54, 82, 96, 131, length - 2]
            a_types = ["TMA", "CMA", "TMA", "CMA", "TMA", "TMA", "Exam"]
            a_weights = [10, 5, 20, 5, 20, 40, 100]
            a_ids = np.arange(next_assessment, next_assessment + len(a_dates))
            next_assessment += len(a_dates)
            assessments.append(pd.DataFrame({
                "code_module": module, "code_presentation": p, "id_assessment": a_ids,
                "assessment_type": a_types, "date": a_dates, "weight": a_weights,
            }))

            # --- students ---
            n = n_per_presentation
            ids = np.arange(next_student, next_student + n)
            next_student += n
            z = rng.normal(size=n)  # latent motivation / engagement
            edu = rng.choice(list(EDUCATION), size=n, p=[0.05, 0.4, 0.35, 0.15, 0.05])
            prev = rng.poisson(0.2, size=n)
            credits = rng.choice([30, 60, 90, 120], size=n, p=[0.1, 0.6, 0.2, 0.1])
            logit = -0.1 - 1.3 * z + 0.4 * prev + np.vectorize(EDUCATION.get)(edu) \
                + 0.004 * (credits - 60)
            at_risk = rng.random(n) < _sigmoid(logit)
            withdrawn = at_risk & (rng.random(n) < 0.6)
            final = np.where(withdrawn, "Withdrawn",
                             np.where(at_risk, "Fail",
                                      np.where(rng.random(n) < 0.2, "Distinction", "Pass")))
            imd = rng.choice(IMD, size=n).astype(object)
            imd[rng.random(n) < 0.03] = np.nan

            info.append(pd.DataFrame({
                "code_module": module, "code_presentation": p, "id_student": ids,
                "gender": rng.choice(["M", "F"], size=n),
                "region": rng.choice(REGIONS, size=n),
                "highest_education": edu, "imd_band": imd,
                "age_band": rng.choice(["0-35", "35-55", "55<="], size=n, p=[0.7, 0.28, 0.02]),
                "num_of_prev_attempts": prev, "studied_credits": credits,
                "disability": rng.choice(["N", "Y"], size=n, p=[0.9, 0.1]),
                "final_result": final,
            }))
            unreg = np.where(withdrawn, rng.integers(-20, 200, size=n), np.nan)
            reg.append(pd.DataFrame({
                "code_module": module, "code_presentation": p, "id_student": ids,
                "date_registration": -rng.integers(1, 150, size=n) + at_risk * rng.integers(0, 20, n),
                "date_unregistration": unreg,
            }))

            # --- daily VLE clicks (vectorised: students x days) ---
            days = np.arange(FIRST_DAY, LAST_DAY + 1)
            fade = at_risk[:, None] * (np.clip(days, 0, None)[None, :] / 60)
            p_active = _sigmoid(-0.6 + 1.0 * z[:, None] - 0.8 * fade)
            active = rng.random((n, len(days))) < p_active
            gone = ~np.isnan(unreg)[:, None] & (days[None, :] >= np.nan_to_num(unreg)[:, None])
            active &= ~gone
            si, di = np.nonzero(active)
            s_vle.append(pd.DataFrame({
                "code_module": module, "code_presentation": p, "id_student": ids[si],
                "id_site": rng.choice(sites, size=len(si)), "date": days[di],
                "sum_click": 1 + rng.poisson(3 * np.exp(0.3 * z[si])),
            }))

            # --- assessment submissions (not the exam) ---
            for a_id, a_date, a_type in zip(a_ids, a_dates, a_types):
                if a_type == "Exam":
                    continue
                submit = rng.random(n) < _sigmoid(1.5 + 1.2 * z - 1.0 * at_risk)
                submit &= np.isnan(unreg) | (unreg > a_date)
                k = submit.sum()
                s_ass.append(pd.DataFrame({
                    "id_assessment": a_id, "id_student": ids[submit],
                    "date_submitted": a_date + np.round(rng.normal(-1 - 2 * z[submit], 3)).astype(int),
                    "is_banked": 0,
                    "score": np.clip(np.round(rng.normal(65 + 12 * z[submit]
                                                         - 8 * at_risk[submit], 12)), 0, 100),
                }))
                assert len(s_ass[-1]) == k

    tables = {
        "courses": pd.DataFrame(courses),
        "assessments": pd.concat(assessments),
        "vle": pd.concat(vle),
        "studentInfo": pd.concat(info),
        "studentRegistration": pd.concat(reg),
        "studentAssessment": pd.concat(s_ass),
        "studentVle": pd.concat(s_vle),
    }
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    print(f"Wrote synthetic OULAD-format data to {out_dir}")
    return out_dir
