"""Utility helpers for clinical-facing TB demo features.

These helpers keep Streamlit UI code lightweight while preserving
clear, reusable logic for severity labels, risk scoring, quality checks,
and prediction history persistence.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


def classify_tb_severity(tb_probability: float) -> str:
    """Map TB probability to multi-class severity buckets.

    Thresholds (inclusive on lower bounds):
    - <0.30: Normal
    - 0.30-0.60: Mild TB
    - 0.60-0.80: Moderate TB
    - >0.80: Severe TB
    """
    if tb_probability < 0.30:
        return "Normal"
    if tb_probability < 0.60:
        return "Mild TB"
    if tb_probability < 0.80:
        return "Moderate TB"
    return "Severe TB"


def derive_risk_level(
    tb_probability: float,
    smoking_status: str,
    symptoms: list[str],
) -> str:
    """Compute a simple rule-based risk level using model and clinical cues."""
    # Base score from model confidence.
    if tb_probability < 0.30:
        score = 0
    elif tb_probability < 0.60:
        score = 2
    elif tb_probability < 0.80:
        score = 3
    else:
        score = 4

    # Add smoking and symptom burden.
    if smoking_status.lower() == "yes":
        score += 1

    symptom_count = len(symptoms)
    if symptom_count == 1:
        score += 1
    elif symptom_count >= 2:
        score += 2

    if score <= 2:
        return "Low"
    if score <= 4:
        return "Medium"
    return "High"


def quality_check_image(image_rgb: np.ndarray) -> dict[str, Any]:
    """Run lightweight quality checks: resolution and blur estimate."""
    h, w = image_rgb.shape[:2]
    min_side = min(h, w)
    total_pixels = h * w

    # Resolution heuristic for chest X-rays in demo setting.
    low_resolution = min_side < 256 or total_pixels < (256 * 256)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blurry = blur_score < 80.0

    warning = low_resolution or blurry
    reasons: list[str] = []
    if low_resolution:
        reasons.append(f"Low resolution ({w}x{h})")
    if blurry:
        reasons.append(f"Possible blur (Laplacian variance={blur_score:.2f})")

    return {
        "width": w,
        "height": h,
        "blur_score": blur_score,
        "low_resolution": low_resolution,
        "blurry": blurry,
        "warning": warning,
        "reasons": reasons,
    }


def explanation_text(tb_probability: float, focus_region: str, severity: str) -> str:
    """Create concise confidence explanation text for clinical display."""
    if tb_probability >= 0.80:
        confidence_phrase = "high confidence"
    elif tb_probability >= 0.60:
        confidence_phrase = "moderate-to-high confidence"
    elif tb_probability >= 0.30:
        confidence_phrase = "moderate confidence"
    else:
        confidence_phrase = "low TB likelihood"

    return (
        f"{severity} predicted with {confidence_phrase}. "
        f"High activation detected in the {focus_region} lung region, "
        "which aligns with the model's learned TB-related patterns."
    )


def bot_explanation(question: str, prediction: str, focus_region: str, risk_level: str) -> str:
    """Return a short 2-3 line rule-based assistant response."""
    q = (question or "").strip().lower()

    if "why" in q or "reason" in q:
        return (
            f"The model prediction is **{prediction}** and the attention map is strongest in the **{focus_region}** region.\n"
            f"Given the image pattern and clinical inputs, the overall risk is **{risk_level}**.\n"
            "This is a decision-support output and should be clinically correlated."
        )

    if "confidence" in q:
        return (
            f"Confidence is derived from the TB probability and mapped to **{prediction}** severity.\n"
            f"Grad-CAM focus in the **{focus_region}** region supports the model's decision pathway.\n"
            "Use this together with symptoms and lab confirmation for final diagnosis."
        )

    return (
        f"Result summary: **{prediction}** with **{risk_level}** risk and focus in **{focus_region}** region.\n"
        "The AI uses both image evidence and provided patient details for this explanation.\n"
        "Please treat this as an assistive tool, not a standalone diagnosis."
    )


def get_sample_images(project_root: Path) -> list[Path]:
    """Collect sample images from supported project paths."""
    candidates = [
        project_root / "data" / "sample_images",
        project_root / "data" / "raw" / "sample_images",
    ]

    files: list[Path] = []
    for folder in candidates:
        if folder.exists():
            files.extend(
                sorted(
                    [
                        p
                        for p in folder.glob("*")
                        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                    ]
                )
            )
    return files


def append_prediction_history(
    history_path: Path,
    prediction: str,
    confidence: float,
    risk_level: str,
) -> None:
    """Append one prediction entry to CSV history."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Prediction": prediction,
                "Confidence": round(confidence, 4),
                "Risk Level": risk_level,
            }
        ]
    )

    if history_path.exists():
        prev = pd.read_csv(history_path)
        out = pd.concat([prev, row], ignore_index=True)
    else:
        out = row

    out.to_csv(history_path, index=False)


def load_prediction_history(history_path: Path) -> pd.DataFrame:
    """Load prediction history if present, else return empty dataframe."""
    if history_path.exists():
        return pd.read_csv(history_path)
    return pd.DataFrame(columns=["Timestamp", "Prediction", "Confidence", "Risk Level"])


# ============================================================================
# FEATURE 13: BATCH STATISTICS AND ANALYSIS
# ============================================================================


def compute_prediction_statistics(history_df: pd.DataFrame) -> dict[str, Any]:
    """Compute statistical summaries of prediction history for dashboard.
    
    Returns dictionary with:
    - total_predictions: count
    - normal_predictions: count and percentage
    - tb_predictions: count and percentage
    - avg_confidence: mean confidence score
    - confidence_std: std dev of confidence
    - risk_distribution: breakdown by Low/Medium/High
    """
    if history_df.empty:
        return {
            "total_predictions": 0,
            "normal_predictions": 0,
            "normal_percentage": 0,
            "tb_predictions": 0,
            "tb_percentage": 0,
            "avg_confidence": 0,
            "confidence_std": 0,
            "risk_distribution": {"Low": 0, "Medium": 0, "High": 0},
        }
    
    # Count predictions by type
    normal_count = 0
    tb_count = 0
    if "Prediction" in history_df.columns:
        normal_count = (history_df["Prediction"] == "Normal").sum()
        tb_count = (history_df["Prediction"].str.contains("TB", case=False, na=False)).sum()
    
    total = len(history_df)
    
    # Confidence stats
    confidence_mean = 0
    confidence_std = 0
    if "Confidence" in history_df.columns:
        confidence_mean = pd.to_numeric(history_df["Confidence"], errors="coerce").mean()
        confidence_std = pd.to_numeric(history_df["Confidence"], errors="coerce").std()
    
    # Risk distribution
    risk_dist = {"Low": 0, "Medium": 0, "High": 0}
    if "Risk Level" in history_df.columns:
        for risk_type in ["Low", "Medium", "High"]:
            risk_dist[risk_type] = (history_df["Risk Level"] == risk_type).sum()
    
    return {
        "total_predictions": total,
        "normal_predictions": normal_count,
        "normal_percentage": 100 * normal_count / total if total > 0 else 0,
        "tb_predictions": tb_count,
        "tb_percentage": 100 * tb_count / total if total > 0 else 0,
        "avg_confidence": confidence_mean,
        "confidence_std": confidence_std,
        "risk_distribution": risk_dist,
    }
