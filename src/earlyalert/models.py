"""Stage 4 - Model definitions: an interpretable baseline and a gradient-boosted challenger."""

from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def make_logistic(cat: list[str], num: list[str], random_state: int = 42) -> Pipeline:
    """Baseline: simple, fast, explainable. Any fancier model must beat this."""
    prep = ColumnTransformer([
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), num),
    ])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state)
    return Pipeline([("prep", prep), ("clf", clf)])


def make_lightgbm(cat: list[str], num: list[str], params: dict, random_state: int = 42) -> Pipeline:
    """Challenger: captures non-linear effects (e.g. 'no clicks AND missed TMA')."""
    prep = ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                   encoded_missing_value=-1), cat),
            ("num", "passthrough", num),  # LightGBM handles missing values natively
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    clf = LGBMClassifier(**params, class_weight="balanced", random_state=random_state, verbose=-1)
    return Pipeline([("prep", prep), ("clf", clf)])
