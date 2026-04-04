"""
src/neural/feature_vectorizer.py

Feature vectorizer aligned EXACTLY with profile_task output.

This module:
- Does NOT modify task_profile.py
- Uses only existing keys
- Is fully deterministic
- Safe for Kaggle
- Ready for multi-label routing training

IMPORTANT:
If profile_task changes, update FEATURE_NAMES carefully.
Order must remain fixed once training starts.
"""

from __future__ import annotations
from typing import Dict, Any, List


# ============================================================
# Utilities
# ============================================================

def _bool(v: Any) -> float:
    return 1.0 if bool(v) else 0.0


def _int(v: Any) -> float:
    try:
        return float(int(v))
    except Exception:
        return 0.0


def _safe_get(profile: Dict[str, Any], key: str, default: Any = False) -> Any:
    return profile[key] if key in profile else default


# ============================================================
# Feature definition (STRICT ORDER)
# ============================================================

FEATURE_NAMES: List[str] = [

    # --- Shape / size relations ---
    "all_same_shape",
    "all_bbox_shape_preserved",
    "all_output_smaller",
    "all_output_larger",

    # --- Component structure ---
    "all_same_component_count",
    "all_same_component_size_multiset",
    "all_same_nonzero_count",
    "component_change",

    # --- Palette / color structure ---
    "all_same_palette",
    "dominant_color_change",
    "likely_color_only",

    # --- Structural signals ---
    "any_mask_signal",
    "any_projection_signal_in_input",
    "any_projection_signal_in_output",
    "any_translation_signal",
    "any_correspondence_signal",
    "any_recolor_correspondence_signal",
    "any_dsl_candidate",

    # --- Object-level signals ---
    "any_singleton_in_input",
    "any_singleton_in_output",
    "any_rare_color_in_input",
    "any_rare_color_in_output",

    # --- Grid structure ---
    "any_empty_rows_cols_in_input",
    "any_empty_rows_cols_in_output",
    "any_frame_in_input",
    "any_frame_in_output",
    "any_tiling_signal_in_input",
    "any_tiling_signal_in_output",

    # --- Meta ---
    "n_train",
]


# ============================================================
# Vectorization
# ============================================================

def vectorize_profile(profile: Dict[str, Any]) -> List[float]:
    """
    Converts profile_task(task) output into fixed numeric vector.
    """

    features: List[float] = []

    # Boolean signals
    for key in FEATURE_NAMES:
        if key == "n_train":
            features.append(_int(_safe_get(profile, key, 0)))
        else:
            features.append(_bool(_safe_get(profile, key, False)))

    return features