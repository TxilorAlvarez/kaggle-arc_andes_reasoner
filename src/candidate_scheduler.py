"""
Candidate scheduler para ANDES REASONER.

Objetivo:
seleccionar y priorizar un subconjunto de solvers e hipótesis
según task profile, family routing y metadata del registry,
reduciendo búsqueda ciega y mejorando recall útil.
"""

from typing import List, Dict, Any, Callable, Optional
from src.solver_registry import get_solver_name, get_solver_meta

SolverFn = Callable[..., Any]


def _is_structurally_hard(profile: Dict[str, Any]) -> bool:
    hard_signals = 0

    hard_signals += int(bool(profile.get("any_dsl_candidate")))
    hard_signals += int(bool(profile.get("any_correspondence_signal")))
    hard_signals += int(bool(profile.get("any_translation_signal")))
    hard_signals += int(bool(profile.get("any_recolor_correspondence_signal")))
    hard_signals += int(bool(profile.get("any_mask_signal")))
    hard_signals += int(bool(profile.get("any_projection_signal_in_input")))
    hard_signals += int(bool(profile.get("any_projection_signal_in_output")))

    if profile.get("component_change"):
        hard_signals += 1

    if profile.get("all_output_smaller") and not profile.get("likely_color_only"):
        hard_signals += 1

    if profile.get("all_output_larger") and not profile.get("likely_color_only"):
        hard_signals += 1

    return hard_signals >= 2


def _score_solver_against_routing(
    solver_name: str,
    profile: Dict[str, Any],
    routing: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
) -> float:
    meta = get_solver_meta(solver_name)
    score = float(meta.get("priority_base", 0.10))

    family_scores = routing.get("family_scores", {})
    subfamily_scores = routing.get("subfamily_scores", {})

    families = meta.get("families", [])
    subfamilies = meta.get("subfamilies", [])
    kind = meta.get("kind", "unknown")

    for fam in families:
        score += 0.42 * family_scores.get(fam, 0.0)

    for sub in subfamilies:
        score += 0.28 * subfamily_scores.get(sub, 0.0)

    if profile.get("all_same_shape") and meta.get("preserves_shape"):
        score += 0.10

    if profile.get("all_output_smaller") and kind in {"crop", "object_select", "frame", "mask_op"}:
        score += 0.16

    if profile.get("all_output_larger") and kind in {"tile", "scale", "pattern"}:
        score += 0.14

    if profile.get("likely_color_only") and kind in {"color_mapping", "contextual_color"}:
        score += 0.24

    if profile.get("any_frame_in_input") and kind in {"frame", "fill", "contextual_color"}:
        score += 0.14

    if profile.get("any_singleton_in_input") and kind in {"outlier", "denoise"}:
        score += 0.18

    if profile.get("any_mask_signal") and kind in {"mask_op", "crop"}:
        score += 0.16

    if profile.get("any_projection_signal_in_input") or profile.get("any_projection_signal_in_output"):
        if kind == "projection":
            score += 0.16

    if profile.get("any_translation_signal") and kind in {"object_correspondence"}:
        score += 0.20

    if profile.get("any_recolor_correspondence_signal") and kind in {"object_correspondence", "contextual_color"}:
        score += 0.18

    hard_task = _is_structurally_hard(profile)
    if hard_task:
        if "correspondence" in families:
            score += 0.30
        if "dsl" in families:
            score += 0.28
        if "mask" in families:
            score += 0.24
        if "projection" in families:
            score += 0.14
        if "object_relation" in families:
            score += 0.12

    if solver_name == "solve_by_color_mapping":
        if profile.get("likely_color_only"):
            score += 0.28
        if profile.get("all_same_shape"):
            score += 0.08

    score -= 0.06 * meta.get("cost", 3)

    if solver_stats:
        solver_hist = solver_stats.get("solver_success", {}).get(solver_name, {})
        valid_rate = solver_hist.get("valid_rate", 0.0)
        win_rate = solver_hist.get("win_rate", 0.0)
        score += 0.14 * valid_rate
        score += 0.18 * win_rate

    return round(score, 6)


def _composition_allowed(meta_a: Dict[str, Any], meta_b: Dict[str, Any], profile: Dict[str, Any]) -> bool:
    if not meta_a.get("composable", True) or not meta_b.get("composable", True):
        return False

    kind_a = meta_a.get("kind", "unknown")
    kind_b = meta_b.get("kind", "unknown")

    banned_pairs = {
        ("identity", "identity"),
        ("gravity", "gravity"),
        ("tile", "tile"),
        ("scale", "scale"),
        ("crop", "crop"),
        ("frame", "frame"),
        ("mask_op", "mask_op"),
    }
    if (kind_a, kind_b) in banned_pairs:
        return False

    if profile.get("likely_color_only"):
        allowed = {
            ("fill", "geometry"),
            ("geometry", "fill"),
            ("frame", "fill"),
        }
        return (kind_a, kind_b) in allowed

    if profile.get("all_output_smaller"):
        allowed = {
            ("crop", "geometry"),
            ("object_select", "geometry"),
            ("frame", "crop"),
            ("mask_op", "crop"),
            ("object_select", "crop"),
        }
        if (kind_a, kind_b) in allowed:
            return True

    if profile.get("all_output_larger"):
        allowed = {
            ("tile", "geometry"),
            ("scale", "geometry"),
            ("pattern", "geometry"),
            ("geometry", "tile"),
        }
        if (kind_a, kind_b) in allowed:
            return True

    generic_allowed = {
        ("geometry", "crop"),
        ("crop", "geometry"),
        ("object_select", "geometry"),
        ("frame", "fill"),
        ("fill", "crop"),
        ("geometry", "fill"),
        ("pattern", "geometry"),
        ("mask_op", "geometry"),
        ("object_select", "crop"),
    }

    return (kind_a, kind_b) in generic_allowed


def _force_include_dynamic(
    dynamic_ranked,
    profile: Dict[str, Any],
    max_dynamic: int,
):
    """
    Garantiza que solvers estructuralmente críticos entren al conjunto dinámico
    cuando la tarea lo amerita.
    """
    hard_task = _is_structurally_hard(profile)

    selected = dynamic_ranked[:max_dynamic]
    selected_names = {name for _, _, name in selected}

    must_have_families = set()
    must_have_names = set()

    if hard_task:
        must_have_families.update({"dsl", "correspondence", "mask"})
        must_have_names.update({
            "solve_dsl_task",
            "solve_object_translation_task",
            "solve_object_recolor_correspondence_task",
            "solve_object_move_recolor_correspondence_task",
            "solve_object_delete_correspondence_task",
            "solve_single_object_selection_task",
            "solve_mask_rule_task",
            "solve_object_mapping_by_color_task",
        })

    elif profile.get("any_mask_signal"):
        must_have_families.add("mask")
        must_have_names.add("solve_mask_rule_task")

    elif profile.get("any_translation_signal") or profile.get("any_recolor_correspondence_signal"):
        must_have_families.add("correspondence")
        must_have_names.update({
            "solve_object_translation_task",
            "solve_object_recolor_correspondence_task",
            "solve_object_move_recolor_correspondence_task",
            "solve_object_delete_correspondence_task",
            "solve_single_object_selection_task",
        })

    extras = []
    for item in dynamic_ranked:
        score, fn, name = item
        if name in selected_names:
            continue

        meta = get_solver_meta(name)
        fams = set(meta.get("families", []))

        if name in must_have_names or (fams & must_have_families):
            extras.append(item)

    merged = selected + extras
    merged.sort(key=lambda x: x[0], reverse=True)

    dedup = []
    seen = set()
    for item in merged:
        _, _, name = item
        if name in seen:
            continue
        seen.add(name)
        dedup.append(item)

    return dedup[:max(max_dynamic, len(selected) + min(4, len(extras)))]


def schedule_candidates(
    static_solvers: List[SolverFn],
    dynamic_solvers: List[SolverFn],
    profile: Dict[str, Any],
    routing: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
    max_static: int = 18,
    max_dynamic: int = 8,
    max_compositions: int = 80,
) -> Dict[str, Any]:
    static_ranked = []
    dynamic_ranked = []

    for fn in static_solvers:
        name = get_solver_name(fn)
        score = _score_solver_against_routing(name, profile, routing, solver_stats)
        static_ranked.append((score, fn, name))

    for fn in dynamic_solvers:
        name = get_solver_name(fn)
        score = _score_solver_against_routing(name, profile, routing, solver_stats)
        dynamic_ranked.append((score, fn, name))

    static_ranked.sort(key=lambda x: x[0], reverse=True)
    dynamic_ranked.sort(key=lambda x: x[0], reverse=True)

    static_ranked = static_ranked[:max_static]

    hard_task = _is_structurally_hard(profile)
    dynamic_top = dynamic_ranked[:max_dynamic]
    merged_dynamic = {name: (score, fn, name) for score, fn, name in dynamic_top}

    for score, fn, name in dynamic_ranked:
        meta = get_solver_meta(name)
        fams = set(meta.get("families", []))

        if name == "solve_by_color_mapping" and profile.get("likely_color_only"):
            merged_dynamic[name] = max(
                merged_dynamic.get(name, (float("-inf"), fn, name)),
                (score + 0.50, fn, name),
                key=lambda x: x[0],
            )

        elif hard_task and "correspondence" in fams:
            merged_dynamic[name] = max(
                merged_dynamic.get(name, (float("-inf"), fn, name)),
                (score + 0.25, fn, name),
                key=lambda x: x[0],
            )

        elif hard_task and "dsl" in fams:
            merged_dynamic[name] = max(
                merged_dynamic.get(name, (float("-inf"), fn, name)),
                (score + 0.25, fn, name),
                key=lambda x: x[0],
            )

        elif profile.get("any_mask_signal") and "mask" in fams:
            merged_dynamic[name] = max(
                merged_dynamic.get(name, (float("-inf"), fn, name)),
                (score + 0.18, fn, name),
                key=lambda x: x[0],
            )

    dynamic_ranked = sorted(merged_dynamic.values(), key=lambda x: x[0], reverse=True)
    dynamic_ranked = _force_include_dynamic(dynamic_ranked, profile, max_dynamic)

    compositions_ranked = []
    top_static = static_ranked[:min(len(static_ranked), max_static)]

    for score_f, f_fn, f_name in top_static:
        meta_f = get_solver_meta(f_name)

        for score_g, g_fn, g_name in top_static:
            if f_name == g_name:
                continue

            meta_g = get_solver_meta(g_name)

            if not _composition_allowed(meta_f, meta_g, profile):
                continue

            comp_score = (
                0.52 * score_f
                + 0.52 * score_g
                - 0.045 * meta_f.get("cost", 3)
                - 0.045 * meta_g.get("cost", 3)
            )

            top_family = routing.get("top_family")
            if top_family in meta_f.get("families", []) or top_family in meta_g.get("families", []):
                comp_score += 0.08

            compositions_ranked.append((round(comp_score, 6), f_fn, g_fn, f_name, g_name))

    compositions_ranked.sort(key=lambda x: x[0], reverse=True)
    compositions_ranked = compositions_ranked[:max_compositions]

    return {
        "static_ranked": static_ranked,
        "dynamic_ranked": dynamic_ranked,
        "compositions_ranked": compositions_ranked,
    }


def summarize_schedule(schedule: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n_static": len(schedule.get("static_ranked", [])),
        "n_dynamic": len(schedule.get("dynamic_ranked", [])),
        "n_compositions": len(schedule.get("compositions_ranked", [])),
        "top_static": [(name, score) for score, _, name in schedule.get("static_ranked", [])[:5]],
        "top_dynamic": [(name, score) for score, _, name in schedule.get("dynamic_ranked", [])[:5]],
        "top_compositions": [
            (f"{f_name}∘{g_name}", score)
            for score, _, _, f_name, g_name in schedule.get("compositions_ranked", [])[:5]
        ],
    }