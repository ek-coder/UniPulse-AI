"""University readiness index scoring engine with explicit missing-evidence tracking."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.config import DEFAULT_UNIVERSITIES_CSV


SCORING_WEIGHTS: Dict[str, Tuple[str, float]] = {
    "digital_infrastructure_score": ("Digital infrastructure", 0.25),
    "research_innovation_score": ("Research and innovation", 0.20),
    "technology_programmes_score": ("Technology programmes", 0.20),
    "industry_collaboration_score": ("Industry collaboration", 0.15),
    "institutional_scale_score": ("Institutional scale", 0.10),
    "innovation_ecosystem_score": ("Innovation ecosystem", 0.10),
}


def load_universities_df(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load and score the 25-university dataset without penalizing missing evidence as zero."""
    path = Path(csv_path or DEFAULT_UNIVERSITIES_CSV)
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)
    score_cols = list(SCORING_WEIGHTS.keys())

    for col in score_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    evidenced_points: List[float] = []
    normalized_scores: List[Optional[float]] = []
    completeness_pcts: List[float] = []
    missing_dims_list: List[str] = []

    for _, row in df.iterrows():
        weighted_sum = 0.0
        available_weight = 0.0
        missing_labels: List[str] = []

        for col, (label, weight) in SCORING_WEIGHTS.items():
            val = row[col]
            if pd.isna(val):
                missing_labels.append(label)
            else:
                weighted_sum += float(val) * weight
                available_weight += weight

        evidenced_points.append(round(weighted_sum, 2))
        completeness_pcts.append(round(available_weight * 100.0, 1))
        if available_weight > 0:
            normalized_scores.append(round(weighted_sum / available_weight, 2))
        else:
            normalized_scores.append(None)
        missing_dims_list.append(", ".join(missing_labels) if missing_labels else "None")

    df["evidenced_weighted_points"] = evidenced_points
    df["readiness_score"] = normalized_scores
    df["evidence_completeness_pct"] = completeness_pcts
    df["missing_dimensions"] = missing_dims_list
    df["has_missing_evidence"] = df["missing_dimensions"] != "None"

    df = df.sort_values(
        by=["readiness_score", "evidenced_weighted_points"],
        ascending=[False, False],
    ).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def get_top_five_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return top five universities with their key strengths, evidence, and scoring rationale."""
    if df.empty:
        return df
    cols = [
        "rank",
        "university_name",
        "state",
        "official_website",
        "readiness_score",
        "evidence_completeness_pct",
        "missing_dimensions",
        "ai_ml_programmes_research",
        "digital_learning_infrastructure",
        "industry_partnerships",
        "innovation_incubation_ecosystem",
        "scoring_rationale",
        "evidence_summary",
        "public_evidence_links",
        "date_checked",
        "source_date",
    ]
    existing = [c for c in cols if c in df.columns]
    return df.head(5)[existing].reset_index(drop=True)
