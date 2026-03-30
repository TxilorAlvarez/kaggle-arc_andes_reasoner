# src/family_router.py
"""
Family router para Fase 12.

Objetivo:
convertir el task profile en prioridades cuantitativas por familia
y subfamilia para guiar candidate scheduling.

Extensiones Fase 12:
- mask reasoning
- projection
- object correspondence
- DSL-lite candidacy
"""

from typing import Dict, Any, Optional
from src.solver_registry import list_known_families, list_known_subfamilies


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _boost(scores: Dict[str, float], key: str, value: float) -> None:
    scores[key] = _clamp(scores.get(key, 0.0) + value)


def _normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    maxv = max(scores.values()) if scores else 1.0
    if maxv <= 0:
        return scores
    return {k: round(v / maxv, 4) for k, v in scores.items()}


def route_families(
    profile: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
    normalize: bool = True,
) -> Dict[str, Any]:
    """
    Devuelve:
    {
        "family_scores": {...},
        "subfamily_scores": {...},
        "top_family": "...",
        "top_subfamily": "...",
    }
    """
    family_scores = {fam: 0.0 for fam in list_known_families()}
    subfamily_scores = {sub: 0.0 for sub in list_known_subfamilies()}

    pairs = profile.get("pairs", [])
    if not pairs:
        return {
            "family_scores": family_scores,
            "subfamily_scores": subfamily_scores,
            "top_family": None,
            "top_subfamily": None,
            "ranked_families": [],
            "ranked_subfamilies": [],
        }

    # =========================================================
    # REGLAS BASE POR FAMILIA
    # =========================================================

    if profile.get("all_same_shape"):
        _boost(family_scores, "shape_preserving", 0.70)

    if profile.get("all_same_shape") and not profile.get("all_same_palette"):
        _boost(family_scores, "color_contextual", 0.90)

    if profile.get("all_output_smaller"):
        _boost(family_scores, "extraction", 0.92)

    if profile.get("all_output_larger"):
        _boost(family_scores, "expansion", 0.92)

    if profile.get("any_frame_in_input") or profile.get("any_frame_in_output"):
        _boost(family_scores, "frame", 0.95)

    if profile.get("component_change"):
        _boost(family_scores, "object_relation", 0.78)

    if profile.get("any_empty_rows_cols_in_input") or profile.get("any_empty_rows_cols_in_output"):
        _boost(family_scores, "compression", 0.72)

    if profile.get("any_tiling_signal_in_input") or profile.get("any_tiling_signal_in_output"):
        _boost(family_scores, "pattern", 0.76)

    if profile.get("any_singleton_in_input") or profile.get("any_rare_color_in_input"):
        _boost(family_scores, "outlier", 0.90)

    # Nuevas familias Fase 12
    if profile.get("any_mask_signal"):
        _boost(family_scores, "mask", 0.82)

    if profile.get("any_projection_signal_in_input") or profile.get("any_projection_signal_in_output"):
        _boost(family_scores, "projection", 0.80)

    if (
        profile.get("any_correspondence_signal")
        or profile.get("any_translation_signal")
        or profile.get("any_recolor_correspondence_signal")
    ):
        _boost(family_scores, "correspondence", 0.86)
        _boost(family_scores, "object_relation", 0.16)

    if profile.get("any_dsl_candidate"):
        _boost(family_scores, "dsl", 0.72)

    # =========================================================
    # REFINAMIENTOS POR SEÑALES
    # =========================================================

    if profile.get("likely_color_only"):
        _boost(family_scores, "color_contextual", 0.25)

    if profile.get("all_same_nonzero_count"):
        _boost(family_scores, "color_contextual", 0.18)
        _boost(family_scores, "shape_preserving", 0.10)

    if profile.get("all_bbox_shape_preserved"):
        _boost(family_scores, "shape_preserving", 0.12)
        _boost(family_scores, "object_relation", 0.08)
        _boost(family_scores, "correspondence", 0.06)

    if profile.get("dominant_color_change"):
        _boost(family_scores, "color_contextual", 0.20)

    if profile.get("all_same_component_count"):
        _boost(family_scores, "shape_preserving", 0.08)
        _boost(family_scores, "correspondence", 0.06)
    else:
        _boost(family_scores, "object_relation", 0.15)

    if profile.get("all_same_component_size_multiset"):
        _boost(family_scores, "object_relation", 0.12)
        _boost(family_scores, "correspondence", 0.08)

    if profile.get("all_output_smaller") and profile.get("any_mask_signal"):
        _boost(family_scores, "mask", 0.14)
        _boost(family_scores, "dsl", 0.08)

    if profile.get("any_projection_signal_in_input") and profile.get("all_same_shape"):
        _boost(family_scores, "projection", 0.10)
        _boost(family_scores, "pattern", 0.06)

    if profile.get("any_translation_signal"):
        _boost(family_scores, "correspondence", 0.18)
        _boost(family_scores, "object_relation", 0.10)

    if profile.get("any_recolor_correspondence_signal"):
        _boost(family_scores, "correspondence", 0.14)
        _boost(family_scores, "color_contextual", 0.10)

    # =========================================================
    # SUBFAMILIAS
    # =========================================================

    if profile.get("likely_color_only") and not profile.get("all_same_palette"):
        _boost(subfamily_scores, "color_swap_global", 0.95)

    if profile.get("any_frame_in_input") and not profile.get("all_same_palette"):
        _boost(subfamily_scores, "color_inside_outside", 0.90)

    if profile.get("any_frame_in_input") or profile.get("any_frame_in_output"):
        _boost(subfamily_scores, "frame_interior_fill", 0.85)

    if profile.get("all_output_smaller") and (
        profile.get("any_empty_rows_cols_in_input") or profile.get("any_empty_rows_cols_in_output")
    ):
        _boost(subfamily_scores, "crop_or_compress", 0.88)

    if profile.get("all_output_larger") and profile.get("any_tiling_signal_in_input"):
        _boost(subfamily_scores, "tile_or_repeat", 0.92)

    if profile.get("any_singleton_in_input") or profile.get("any_rare_color_in_input"):
        _boost(subfamily_scores, "single_pixel_outlier", 0.95)

    if profile.get("all_same_shape") and profile.get("dominant_color_change"):
        _boost(subfamily_scores, "recolor_by_object_or_context", 0.75)

    if profile.get("component_change") and profile.get("all_same_shape"):
        _boost(subfamily_scores, "object_rearrangement", 0.72)

    # Nuevas subfamilias Fase 12
    if profile.get("any_projection_signal_in_input") or profile.get("any_projection_signal_in_output"):
        _boost(subfamily_scores, "projection_lines", 0.88)

    if profile.get("any_translation_signal"):
        _boost(subfamily_scores, "object_translation", 0.92)

    if profile.get("any_recolor_correspondence_signal"):
        _boost(subfamily_scores, "object_recolor_correspondence", 0.88)

    if profile.get("any_dsl_candidate"):
        _boost(subfamily_scores, "dsl_candidate", 0.78)

    if profile.get("any_mask_signal") and profile.get("all_output_smaller"):
        _boost(subfamily_scores, "crop_or_compress", 0.18)

    # =========================================================
    # AJUSTE FINO USANDO PARES
    # =========================================================

    avg_density_delta = sum(p.get("density_delta", 0.0) for p in pairs) / len(pairs)
    avg_new_colors = sum(p.get("new_colors_in_output", 0) for p in pairs) / len(pairs)
    avg_lost_colors = sum(p.get("lost_colors", 0) for p in pairs) / len(pairs)
    avg_match_ratio = sum(p.get("match_ratio", 0.0) for p in pairs) / len(pairs)

    if avg_density_delta < 0.05 and not profile.get("all_same_palette"):
        _boost(family_scores, "color_contextual", 0.12)

    if avg_new_colors > 0 or avg_lost_colors > 0:
        _boost(family_scores, "color_contextual", 0.12)

    if avg_density_delta > 0.15 and profile.get("all_same_shape"):
        _boost(family_scores, "object_relation", 0.08)
        _boost(family_scores, "frame", 0.05)

    if avg_match_ratio >= 0.5:
        _boost(family_scores, "correspondence", 0.10)
        _boost(family_scores, "dsl", 0.05)

    # =========================================================
    # HISTORIAL OPCIONAL
    # =========================================================
    if solver_stats:
        family_history = solver_stats.get("family_success", {})
        for fam, extra in family_history.items():
            if fam in family_scores:
                _boost(family_scores, fam, min(0.10, extra))

    if normalize:
        family_scores = _normalize(family_scores)
        subfamily_scores = _normalize(subfamily_scores)

    ranked_families = sorted(family_scores.items(), key=lambda x: x[1], reverse=True)
    ranked_subfamilies = sorted(subfamily_scores.items(), key=lambda x: x[1], reverse=True)

    top_family = ranked_families[0][0] if ranked_families else None
    top_subfamily = ranked_subfamilies[0][0] if ranked_subfamilies else None

    return {
        "family_scores": family_scores,
        "subfamily_scores": subfamily_scores,
        "top_family": top_family,
        "top_subfamily": top_subfamily,
        "ranked_families": ranked_families,
        "ranked_subfamilies": ranked_subfamilies,
    }


def explain_routing(profile: Dict[str, Any], routing: Dict[str, Any]) -> Dict[str, Any]:
    """
    Devuelve explicación ligera útil para debug/logging.
    """
    reasons = []

    if profile.get("all_same_shape") and not profile.get("all_same_palette"):
        reasons.append("same_shape + palette_change -> color_contextual")

    if profile.get("all_output_smaller"):
        reasons.append("outputs consistently smaller -> extraction")

    if profile.get("all_output_larger"):
        reasons.append("outputs consistently larger -> expansion")

    if profile.get("any_frame_in_input") or profile.get("any_frame_in_output"):
        reasons.append("frame signal detected -> frame")

    if profile.get("component_change"):
        reasons.append("component count changes -> object_relation")

    if profile.get("any_singleton_in_input") or profile.get("any_rare_color_in_input"):
        reasons.append("singleton/rare color detected -> outlier")

    if profile.get("any_tiling_signal_in_input") or profile.get("any_tiling_signal_in_output"):
        reasons.append("row/col repetition signal -> pattern")

    if profile.get("any_mask_signal"):
        reasons.append("mask/crop structure signal detected -> mask")

    if profile.get("any_projection_signal_in_input") or profile.get("any_projection_signal_in_output"):
        reasons.append("sparse row/column activation -> projection")

    if profile.get("any_correspondence_signal"):
        reasons.append("object matching signal detected -> correspondence")

    if profile.get("any_dsl_candidate"):
        reasons.append("structured compositional candidate -> dsl")

    return {
        "top_family": routing.get("top_family"),
        "top_subfamily": routing.get("top_subfamily"),
        "reasons": reasons,
        "ranked_families": routing.get("ranked_families", [])[:5],
        "ranked_subfamilies": routing.get("ranked_subfamilies", [])[:5],
    }