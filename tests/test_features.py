import pandas as pd

from earlyalert.data.validate import validate_features, validate_raw
from earlyalert.features import ID_COLS, build_features


def test_raw_and_features_pass_validation(raw, features):
    validate_raw(raw)
    validate_features(features)


def test_one_row_per_enrolment(features):
    assert not features.duplicated(ID_COLS).any()


def test_target_is_fail_or_withdrawn(features):
    expected = features["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    assert (features["target"] == expected).all()


def test_students_gone_before_cutoff_are_excluded(raw, features):
    reg = raw["studentRegistration"]
    gone = reg[reg["date_unregistration"] <= 28][ID_COLS]
    assert len(gone) > 0
    assert features.merge(gone, on=ID_COLS).empty


def test_no_future_leakage(raw):
    """Changing anything AFTER the cutoff must not change any feature."""
    before = build_features(raw, cutoff_day=28)

    tampered = {k: v.copy() for k, v in raw.items()}
    vle = tampered["studentVle"]
    vle.loc[vle["date"] >= 28, "sum_click"] *= 100
    sa = tampered["studentAssessment"]
    sa.loc[sa["date_submitted"] >= 28, "score"] = 0
    after = build_features(tampered, cutoff_day=28)

    pd.testing.assert_frame_equal(before, after)
