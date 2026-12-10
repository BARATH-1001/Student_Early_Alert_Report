"""Stage 2 - Data validation with pandera.

Catch broken or surprising data *before* it reaches the model: wrong columns,
impossible values, duplicate students, unknown outcome labels.
"""

from __future__ import annotations

import pandas as pd

try:  # pandera >= 0.20
    import pandera.pandas as pa
except ImportError:  # pragma: no cover
    import pandera as pa

from pandera import Check, Column

PRESENTATION = Check.str_matches(r"^\d{4}[BJ]$")
FINAL_RESULTS = ["Pass", "Fail", "Withdrawn", "Distinction"]

RAW_SCHEMAS = {
    "studentInfo": pa.DataFrameSchema(
        {
            "code_module": Column(nullable=False),
            "code_presentation": Column(checks=PRESENTATION),
            "id_student": Column(int, Check.gt(0)),
            "gender": Column(checks=Check.isin(["M", "F"])),
            "highest_education": Column(nullable=False),
            "imd_band": Column(nullable=True),
            "age_band": Column(nullable=False),
            "num_of_prev_attempts": Column(int, Check.ge(0)),
            "studied_credits": Column(int, Check.gt(0)),
            "disability": Column(checks=Check.isin(["Y", "N"])),
            "final_result": Column(checks=Check.isin(FINAL_RESULTS)),
        },
        unique=["code_module", "code_presentation", "id_student"],
    ),
    "studentRegistration": pa.DataFrameSchema(
        {
            "id_student": Column(int),
            "date_registration": Column(float, nullable=True, coerce=True),
            "date_unregistration": Column(float, nullable=True, coerce=True),
        }
    ),
    "assessments": pa.DataFrameSchema(
        {
            "id_assessment": Column(int, unique=True),
            "assessment_type": Column(checks=Check.isin(["TMA", "CMA", "Exam"])),
            "date": Column(float, nullable=True, coerce=True),
            "weight": Column(float, Check.in_range(0, 100), coerce=True),
        }
    ),
    "studentAssessment": pa.DataFrameSchema(
        {
            "id_assessment": Column(int),
            "id_student": Column(int),
            "date_submitted": Column(int),
            "score": Column(float, Check.in_range(0, 100), nullable=True, coerce=True),
        }
    ),
    "studentVle": pa.DataFrameSchema(
        {
            "id_student": Column(checks=Check.gt(0)),
            "id_site": Column(checks=Check.gt(0)),
            "sum_click": Column(checks=Check.gt(0)),
        }
    ),
    "vle": pa.DataFrameSchema({"id_site": Column(int, unique=True), "activity_type": Column()}),
}


def validate_raw(tables: dict[str, pd.DataFrame]) -> None:
    """Raise pandera.errors.SchemaErrors listing *all* problems found."""
    for name, schema in RAW_SCHEMAS.items():
        schema.validate(tables[name], lazy=True)
    print(f"Raw data validation passed ({len(RAW_SCHEMAS)} tables).")


def validate_features(df: pd.DataFrame) -> None:
    schema = pa.DataFrameSchema(
        {
            "target": Column(int, Check.isin([0, 1])),
            "total_clicks": Column(checks=Check.ge(0)),
            "active_days": Column(checks=Check.ge(0)),
            "submission_rate": Column(checks=Check.in_range(0, 1), nullable=True),
            "mean_score": Column(checks=Check.in_range(0, 100), nullable=True),
        },
        unique=["code_module", "code_presentation", "id_student"],
    )
    schema.validate(df, lazy=True)
    print(f"Feature validation passed ({len(df):,} rows).")
