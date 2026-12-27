"""Student dataset ingestion, validation, and descriptive academic metrics."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import io

import pandas as pd

from core.config import CUSTOM_STUDENTS_CSV, DEFAULT_STUDENTS_CSV


REQUIRED_COLUMNS = ("student_id", "department", "attendance_pct")
OPTIONAL_NUMERIC_COLUMNS = (
    "semester",
    "internal_marks",
    "external_marks",
    "total_marks",
    "credits_earned",
    "assignments_submitted_pct",
    "lms_engagement_score",
)

ATTENDANCE_BINS = [-1, 59.999, 74.999, 84.999, 94.999, 100.0]
ATTENDANCE_LABELS = ["Below 60%", "60–74%", "75–84%", "85–94%", "95–100%"]


class StudentDataError(ValueError):
    """Raised when an uploaded student CSV is malformed or missing required fields."""


@dataclass
class StudentDatasetSummary:
    """Summary KPIs calculated directly from the active student dataset."""

    total_students: int
    avg_attendance: float
    avg_marks: Optional[float]
    below_baseline_count: int
    departments: List[str]
    is_custom_dataset: bool
    source_name: str


def validate_and_normalize_students_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and coerce numeric metrics cleanly."""
    normalized = df.copy()
    normalized.columns = [str(c).strip().lower() for c in normalized.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in normalized.columns]
    if missing:
        raise StudentDataError(
            f"CSV is missing required column(s): {', '.join(missing)}. "
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    if normalized.empty:
        raise StudentDataError("The student CSV contains 0 rows.")

    normalized["student_id"] = normalized["student_id"].astype(str).str.strip()
    normalized["department"] = normalized["department"].astype(str).str.strip()
    normalized["attendance_pct"] = pd.to_numeric(normalized["attendance_pct"], errors="coerce")

    if normalized["attendance_pct"].isna().any():
        bad_count = int(normalized["attendance_pct"].isna().sum())
        raise StudentDataError(
            f"{bad_count} row(s) have invalid non-numeric values in 'attendance_pct'."
        )

    normalized["attendance_pct"] = normalized["attendance_pct"].clip(0.0, 100.0)

    for col in OPTIONAL_NUMERIC_COLUMNS:
        if col in normalized.columns:
            normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    if "total_marks" not in normalized.columns and {
        "internal_marks",
        "external_marks",
    }.issubset(normalized.columns):
        normalized["total_marks"] = (
            normalized["internal_marks"].fillna(0) + normalized["external_marks"].fillna(0)
        )

    return normalized


def load_students_csv(source: Union[Path, bytes, io.BytesIO]) -> pd.DataFrame:
    """Load and validate a student CSV from path or uploaded bytes."""
    try:
        if isinstance(source, Path):
            df = pd.read_csv(source)
        elif isinstance(source, bytes):
            df = pd.read_csv(io.BytesIO(source))
        else:
            df = pd.read_csv(source)
    except Exception as exc:
        raise StudentDataError(f"Could not parse CSV file: {exc}") from exc

    return validate_and_normalize_students_df(df)


def get_active_students_df() -> Tuple[pd.DataFrame, bool, str]:
    """Return active student DataFrame, preferring user-imported CSV if present."""
    if CUSTOM_STUDENTS_CSV.exists():
        return load_students_csv(CUSTOM_STUDENTS_CSV), True, CUSTOM_STUDENTS_CSV.name
    if DEFAULT_STUDENTS_CSV.exists():
        return load_students_csv(DEFAULT_STUDENTS_CSV), False, DEFAULT_STUDENTS_CSV.name
    return pd.DataFrame(), False, "None"


def save_custom_students_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Validate and persist a compatible uploaded student CSV."""
    df = load_students_csv(raw_bytes)
    CUSTOM_STUDENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_STUDENTS_CSV.write_bytes(raw_bytes)
    return df


def reset_to_sample_students() -> None:
    """Remove custom uploaded student CSV and revert to bundled sample data."""
    if CUSTOM_STUDENTS_CSV.exists():
        CUSTOM_STUDENTS_CSV.unlink()


def compute_attendance_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket student attendance into standard policy bands."""
    if df.empty:
        return pd.DataFrame({"Bucket": ATTENDANCE_LABELS, "Students": [0] * len(ATTENDANCE_LABELS)})

    bucketed = pd.cut(
        df["attendance_pct"],
        bins=ATTENDANCE_BINS,
        labels=ATTENDANCE_LABELS,
        include_lowest=True,
    )
    counts = bucketed.value_counts().reindex(ATTENDANCE_LABELS, fill_value=0)
    return pd.DataFrame({"Bucket": counts.index.tolist(), "Students": counts.values.tolist()})


def compute_department_breakdown(
    df: pd.DataFrame,
    baseline_threshold: float = 75.0,
) -> pd.DataFrame:
    """Compute per-department student counts, average attendance, and baseline counts."""
    if df.empty:
        return pd.DataFrame(
            columns=["Department", "Students", "Avg. attendance (%)", "Below baseline"]
        )

    agg_dict: Dict[str, tuple] = {
        "Students": ("student_id", "count"),
        "Avg. attendance (%)": ("attendance_pct", "mean"),
        "Below baseline": ("attendance_pct", lambda s: int((s < baseline_threshold).sum())),
    }
    if "total_marks" in df.columns and df["total_marks"].notna().any():
        agg_dict["Avg. marks"] = ("total_marks", "mean")

    grouped = df.groupby("department", as_index=False).agg(**agg_dict)
    grouped = grouped.rename(columns={"department": "Department"})
    grouped["Avg. attendance (%)"] = grouped["Avg. attendance (%)"].round(1)
    if "Avg. marks" in grouped.columns:
        grouped["Avg. marks"] = grouped["Avg. marks"].round(1)
    return grouped.sort_values("Students", ascending=False).reset_index(drop=True)
