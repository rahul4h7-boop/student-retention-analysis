"""Checks on the dataset contract and the derived engagement measures."""
import numpy as np
import pytest

from retention.data import ACADEMIC_COLS, COURSES, STEM_COURSES, load, outcome_table, stem


@pytest.fixture(scope="module")
def df():
    return load()


def test_expected_shape_and_outcomes(df):
    assert len(df) == 4424
    assert set(df.Target) == {"Dropout", "Enrolled", "Graduate"}
    # 'left' must mean dropout only — 'Enrolled' students have not left
    assert df.left.sum() == (df.Target == "Dropout").sum()
    assert df.loc[df.Target == "Enrolled", "left"].sum() == 0


def test_course_codes_are_all_named(df):
    assert set(df.Course.unique()) <= set(COURSES)
    assert df.course_name.notna().all()
    assert STEM_COURSES <= set(COURSES)


def test_stem_subset_is_nonempty_and_consistent(df):
    sd = stem(df)
    assert 1000 < len(sd) < len(df)
    assert sd.is_stem.all()
    assert set(sd.Course.unique()) <= STEM_COURSES


def test_pass_rate_is_a_fraction_and_handles_zero_enrolment(df):
    for t in ("1st", "2nd"):
        r = df[f"pass_rate_{t}"]
        assert r.between(0, 1).all(), f"{t} pass rate out of range"
        zero = df[f"Curricular units {t} sem (enrolled)"] == 0
        if zero.any():
            assert (r[zero] == 0).all()      # no division-by-zero NaNs leak through


def test_pass_rate_matches_manual_computation(df):
    sub = df[df["Curricular units 1st sem (enrolled)"] > 0].head(200)
    manual = sub["Curricular units 1st sem (approved)"] / sub["Curricular units 1st sem (enrolled)"]
    assert np.allclose(sub.pass_rate_1st, manual)


def test_no_missing_values_in_modelling_features(df):
    assert df[ACADEMIC_COLS].notna().all().all()
    assert np.isfinite(df[ACADEMIC_COLS].to_numpy(dtype=float)).all()


def test_outcome_table_percentages(df):
    t = outcome_table(df)
    assert t.left_pct.between(0, 100).all()
    assert len(t) == df.course_name.nunique()
    assert t.students.sum() == len(df)
