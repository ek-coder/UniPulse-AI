"""Pytest suite for student data loading, attendance policy simulation, and university scoring."""

import pandas as pd
import pytest

from analytics.simulator import simulate_attendance_policy
from analytics.student_data import StudentDataError, validate_and_normalize_students_df
from analytics.university_scoring import load_universities_df
from core.config import DEFAULT_STUDENTS_CSV, DEFAULT_UNIVERSITIES_CSV


def test_simulator_exact_counts_and_delta():
    df = pd.DataFrame(
        {
            "student_id": ["S1", "S2", "S3", "S4", "S5"],
            "department": ["CS", "CS", "ME", "ME", "CE"],
            "attendance_pct": [92.0, 80.0, 74.0, 68.0, 85.0],
        }
    )
    res = simulate_attendance_policy(df, proposed_threshold=85.0, baseline_threshold=75.0)
    assert res.total_students == 5
    assert res.baseline_below == 2  # S3 (74), S4 (68)
    assert res.below_threshold == 3  # S2 (80), S3 (74), S4 (68)
    assert res.at_or_above == 2  # S1 (92), S5 (85)
    assert res.delta_affected == 1
    assert res.newly_affected_count == 1
    assert res.newly_affected_students["student_id"].tolist() == ["S2"]


def test_simulator_sample_dataset_consistency():
    df = pd.read_csv(DEFAULT_STUDENTS_CSV)
    res = simulate_attendance_policy(df, proposed_threshold=85.0, baseline_threshold=75.0)
    assert res.total_students == 1000
    assert res.at_or_above + res.below_threshold == res.total_students
    assert res.below_threshold - res.baseline_below == res.delta_affected
    assert res.department_breakdown["Students"].sum() == 1000


def test_student_csv_validation_rejects_missing_columns():
    bad_df = pd.DataFrame({"id": [1, 2], "dept": ["CS", "ME"]})
    with pytest.raises(StudentDataError):
        validate_and_normalize_students_df(bad_df)


def test_university_scoring_marks_missing_without_zero_penalty():
    df = load_universities_df(DEFAULT_UNIVERSITIES_CSV)
    assert len(df) == 25
    required_part_c = {
        "university_name",
        "state",
        "official_website",
        "ai_ml_programmes_research",
        "digital_learning_infrastructure",
        "industry_partnerships",
        "innovation_incubation_ecosystem",
        "public_evidence_links",
        "readiness_score",
        "rank",
        "missing_dimensions",
        "date_checked",
    }
    assert required_part_c.issubset(df.columns)
    assert df["has_missing_evidence"].any()
    # Institutions with missing evidence should have completeness < 100% and explicit labels
    missing_rows = df[df["has_missing_evidence"]]
    assert (missing_rows["evidence_completeness_pct"] < 100.0).all()
    assert (missing_rows["missing_dimensions"] != "None").all()
