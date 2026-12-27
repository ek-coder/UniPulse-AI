"""Exploratory academic support indicator (not a disciplinary or exam-eligibility decision)."""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


SUPPORT_DISCLAIMER = (
    "Academic support indicators are exploratory advising signals derived from synthetic or "
    "imported institutional indicators. They are NOT disciplinary judgments and never determine "
    "actual examination eligibility."
)

MODEL_LIMITATIONS = [
    "Trained on historical or synthetic multi-factor indicators; correlation does not imply causation.",
    "Does not capture medical exemptions, approved co-curricular leave, or faculty condonation.",
    "Threshold sensitivity can shift borderline students between Low and Medium tiers.",
    "Must only be used by human advisors to prioritize proactive academic outreach.",
]


@dataclass
class SupportModelResult:
    """Output of the academic support classifier."""

    df_with_tiers: pd.DataFrame
    tier_counts: Dict[str, int]
    feature_weights: Dict[str, float]
    model_used: str


def _derive_reference_label(df: pd.DataFrame) -> np.ndarray:
    """Generate transparent binary training target for fitting logistic indicator weights."""
    att = df["attendance_pct"].to_numpy(dtype=float)
    marks = (
        df["total_marks"].fillna(df["total_marks"].median()).to_numpy(dtype=float)
        if "total_marks" in df.columns and df["total_marks"].notna().any()
        else np.full(len(df), 65.0)
    )
    assign = (
        df["assignments_submitted_pct"].fillna(75.0).to_numpy(dtype=float)
        if "assignments_submitted_pct" in df.columns and df["assignments_submitted_pct"].notna().any()
        else np.full(len(df), 75.0)
    )
    need_support = (att < 75.0) | ((att < 80.0) & (marks < 55.0)) | (assign < 55.0)
    return need_support.astype(int)


def classify_support_tiers(df: pd.DataFrame) -> SupportModelResult:
    """Assign Low / Medium / High academic support tiers using scikit-learn LogisticRegression.

    Falls back gracefully to a transparent rule-based indicator if the imported dataset has
    only one class or very few rows.
    """
    out = df.copy()
    if out.empty:
        out["support_score"] = pd.Series(dtype=float)
        out["support_tier"] = pd.Series(dtype=str)
        return SupportModelResult(
            df_with_tiers=out,
            tier_counts={"Low": 0, "Medium": 0, "High": 0},
            feature_weights={},
            model_used="Empty dataset",
        )

    candidate_features = [
        col
        for col in (
            "attendance_pct",
            "total_marks",
            "assignments_submitted_pct",
            "lms_engagement_score",
        )
        if col in out.columns and out[col].notna().sum() >= max(5, int(len(out) * 0.5))
    ]
    if not candidate_features:
        candidate_features = ["attendance_pct"]

    X_df = out[candidate_features].copy()
    for col in candidate_features:
        X_df[col] = X_df[col].fillna(X_df[col].median())

    y = _derive_reference_label(out)
    unique_classes = np.unique(y)

    feature_weights: Dict[str, float] = {}
    if len(out) >= 20 and len(unique_classes) == 2:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_df.to_numpy(dtype=float))
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(X_scaled, y)
        probs = clf.predict_proba(X_scaled)[:, 1]
        for fname, coef in zip(candidate_features, clf.coef_[0]):
            feature_weights[fname] = round(float(coef), 3)
        model_used = "LogisticRegression (standardized multi-factor support indicator)"
    else:
        # Transparent rule-based fallback for tiny or homogeneous custom CSVs
        att_risk = np.clip((85.0 - out["attendance_pct"].to_numpy(dtype=float)) / 35.0, 0.0, 1.0)
        if "total_marks" in out.columns and out["total_marks"].notna().any():
            marks_risk = np.clip((70.0 - out["total_marks"].fillna(65.0).to_numpy(dtype=float)) / 40.0, 0.0, 1.0)
            probs = 0.65 * att_risk + 0.35 * marks_risk
        else:
            probs = att_risk
        feature_weights = {"attendance_pct": -1.0}
        model_used = "Rule-based fallback (limited sample variance)"

    out["support_score"] = np.round(probs * 100.0, 1)
    tiers: List[str] = []
    for p in probs:
        if p >= 0.65:
            tiers.append("High")
        elif p >= 0.30:
            tiers.append("Medium")
        else:
            tiers.append("Low")
    out["support_tier"] = tiers

    counts = {
        "Low": int((out["support_tier"] == "Low").sum()),
        "Medium": int((out["support_tier"] == "Medium").sum()),
        "High": int((out["support_tier"] == "High").sum()),
    }
    return SupportModelResult(
        df_with_tiers=out,
        tier_counts=counts,
        feature_weights=feature_weights,
        model_used=model_used,
    )
