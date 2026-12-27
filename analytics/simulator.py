"""Attendance policy threshold simulator over individual student records."""

from dataclasses import dataclass

import pandas as pd


SIMULATOR_DISCLAIMER = (
    "Policy simulation applies the proposed attendance threshold directly to current student "
    "records. It does not forecast future attendance or determine actual exam eligibility."
)


@dataclass
class SimulationResult:
    """Computed impact of changing the minimum attendance threshold."""

    total_students: int
    baseline_threshold: float
    proposed_threshold: float
    at_or_above: int
    below_threshold: int
    baseline_below: int
    delta_affected: int
    newly_affected_count: int
    relieved_count: int
    department_breakdown: pd.DataFrame
    newly_affected_students: pd.DataFrame


def simulate_attendance_policy(
    df: pd.DataFrame,
    proposed_threshold: float,
    baseline_threshold: float = 75.0,
) -> SimulationResult:
    """Compare a proposed minimum attendance threshold against the baseline policy."""
    if df.empty:
        empty_dept = pd.DataFrame(
            columns=[
                "Department",
                "Students",
                "Baseline below",
                "Proposed below",
                "Net change",
                "Proposed affected (%)",
            ]
        )
        return SimulationResult(
            total_students=0,
            baseline_threshold=baseline_threshold,
            proposed_threshold=proposed_threshold,
            at_or_above=0,
            below_threshold=0,
            baseline_below=0,
            delta_affected=0,
            newly_affected_count=0,
            relieved_count=0,
            department_breakdown=empty_dept,
            newly_affected_students=df.copy(),
        )

    work = df.copy()
    work["baseline_below"] = work["attendance_pct"] < baseline_threshold
    work["proposed_below"] = work["attendance_pct"] < proposed_threshold
    work["newly_affected"] = (~work["baseline_below"]) & work["proposed_below"]
    work["relieved"] = work["baseline_below"] & (~work["proposed_below"])

    total = len(work)
    below = int(work["proposed_below"].sum())
    at_or_above = total - below
    baseline_below = int(work["baseline_below"].sum())
    delta = below - baseline_below

    dept_df = (
        work.groupby("department", as_index=False)
        .agg(
            Students=("student_id", "count"),
            **{
                "Baseline below": ("baseline_below", "sum"),
                "Proposed below": ("proposed_below", "sum"),
            },
        )
        .rename(columns={"department": "Department"})
    )
    dept_df["Baseline below"] = dept_df["Baseline below"].astype(int)
    dept_df["Proposed below"] = dept_df["Proposed below"].astype(int)
    dept_df["Net change"] = dept_df["Proposed below"] - dept_df["Baseline below"]
    dept_df["Proposed affected (%)"] = (
        (dept_df["Proposed below"] / dept_df["Students"]) * 100.0
    ).round(1)
    dept_df = dept_df.sort_values("Proposed below", ascending=False).reset_index(drop=True)

    newly_df = (
        work[work["newly_affected"]]
        .drop(columns=["baseline_below", "proposed_below", "newly_affected", "relieved"])
        .sort_values("attendance_pct", ascending=True)
        .reset_index(drop=True)
    )

    return SimulationResult(
        total_students=total,
        baseline_threshold=baseline_threshold,
        proposed_threshold=proposed_threshold,
        at_or_above=at_or_above,
        below_threshold=below,
        baseline_below=baseline_below,
        delta_affected=delta,
        newly_affected_count=int(work["newly_affected"].sum()),
        relieved_count=int(work["relieved"].sum()),
        department_breakdown=dept_df,
        newly_affected_students=newly_df,
    )
