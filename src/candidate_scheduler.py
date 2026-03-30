# src/candidate_scheduler.py
"""
Candidate scheduler para Fase 11.

Objetivo:
seleccionar y priorizar un subconjunto de solvers e hipótesis
según task profile, family routing y metadata del registry,
reduciendo la búsqueda ciega.
"""

from typing import List, Dict, Any, Callable, Tuple, Optional
from src.solver_registry import get_solver_name, get_solver_meta

SolverFn = Callable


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

    # Boost por familias
    for fam in meta.get("families", []):
        score += 0.50 * family_scores.get(fam, 0.0)

    # Boost por subfamilias
    for sub in meta.get("subfamilies", []):
        score += 0.35 * subfamily_scores.get(sub, 0.0)

    # Ajustes por propiedades del perfil
    if profile.get("all_same_shape") and meta.get("preserves_shape"):
        score += 0.12

    if profile.get("all_output_smaller") and meta.get("kind") in {"crop", "object_select", "frame"}:
        score += 0.15

    if profile.get("all_output_larger") and meta.get("kind") in {"tile", "scale", "pattern"}:
        score += 0.15

    if profile.get("likely_color_only") and meta.get("kind") in {"color_mapping", "contextual_color"}:
        score += 0.18

    if profile.get("any_frame_in_input") and meta.get("kind") in {"frame", "fill", "contextual_color"}:
        score += 0.16

    if profile.get("any_singleton_in_input") and meta.get("kind") == "outlier":
        score += 0.20

    # Penalización ligera por costo
    score -= 0.05 * meta.get("cost", 3)

    # Historial opcional por solver
    if solver_stats:
        solver_hist = solver_stats.get("solver_success", {}).get(solver_name, {})
        valid_rate = solver_hist.get("valid_rate", 0.0)
        win_rate = solver_hist.get("win_rate", 0.0)
        score += 0.20 * valid_rate
        score += 0.25 * win_rate

    return round(score, 6)


def _composition_allowed(meta_a: Dict[str, Any], meta_b: Dict[str, Any], profile: Dict[str, Any]) -> bool:
    """
    Decide si conviene considerar composición a∘b.
    a(b(x))
    """

    if not meta_a.get("composable", True) or not meta_b.get("composable", True):
        return False

    kind_a = meta_a.get("kind", "unknown")
    kind_b = meta_b.get("kind", "unknown")

    # Evitar composiciones redundantes o poco útiles
    banned_pairs = {
        ("identity", "identity"),
        ("gravity", "gravity"),
        ("tile", "tile"),
        ("scale", "scale"),
        ("crop", "crop"),
    }
    if (kind_a, kind_b) in banned_pairs:
        return False

    # Reglas suaves por perfil
    if profile.get("all_output_smaller"):
        allowed = {
            ("crop", "geometry"),
            ("crop", "fill"),
            ("object_select", "geometry"),
            ("frame", "crop"),
            ("frame", "fill"),
            ("geometry", "crop"),
        }
        if (kind_a, kind_b) in allowed:
            return True

    if profile.get("all_output_larger"):
        allowed = {
            ("tile", "geometry"),
            ("scale", "geometry"),
            ("pattern", "geometry"),
            ("geometry", "tile"),
            ("geometry", "scale"),
        }
        if (kind_a, kind_b) in allowed:
            return True

    if profile.get("likely_color_only"):
        allowed = {
            ("fill", "geometry"),
            ("geometry", "fill"),
            ("frame", "fill"),
        }
        if (kind_a, kind_b) in allowed:
            return True

    # Composiciones generales permitidas
    generic_allowed = {
        ("geometry", "crop"),
        ("crop", "geometry"),
        ("object_select", "geometry"),
        ("geometry", "object_select"),
        ("frame", "fill"),
        ("fill", "crop"),
        ("geometry", "fill"),
        ("fill", "geometry"),
        ("pattern", "geometry"),
        ("geometry", "pattern"),
    }

    return (kind_a, kind_b) in generic_allowed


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
    """
    Retorna un plan de evaluación:

    {
        "static_ranked": [(score, fn, name), ...],
        "dynamic_ranked": [(score, fn, name), ...],
        "compositions_ranked": [(score, f, g, f_name, g_name), ...]
    }
    """
    static_ranked = []
    dynamic_ranked = []

    # Rankear estáticos
    for fn in static_solvers:
        name = get_solver_name(fn)
        score = _score_solver_against_routing(name, profile, routing, solver_stats)
        static_ranked.append((score, fn, name))

    static_ranked.sort(key=lambda x: x[0], reverse=True)
    static_ranked = static_ranked[:max_static]

    # Rankear dinámicos
    for fn in dynamic_solvers:
        name = get_solver_name(fn)
        score = _score_solver_against_routing(name, profile, routing, solver_stats)
        dynamic_ranked.append((score, fn, name))

    dynamic_ranked.sort(key=lambda x: x[0], reverse=True)
    dynamic_ranked = dynamic_ranked[:max_dynamic]

    # Composiciones podadas solo sobre top estáticos
    compositions_ranked = []
    top_static = static_ranked[: min(len(static_ranked), max_static)]

    for score_f, f_fn, f_name in top_static:
        meta_f = get_solver_meta(f_name)

        for score_g, g_fn, g_name in top_static:
            if f_name == g_name:
                continue

            meta_g = get_solver_meta(g_name)

            if not _composition_allowed(meta_f, meta_g, profile):
                continue

            # score aproximado de composición
            comp_score = (
                0.55 * score_f
                + 0.55 * score_g
                - 0.04 * meta_f.get("cost", 3)
                - 0.04 * meta_g.get("cost", 3)
            )

            # Bonus si familias encajan con top family
            top_family = routing.get("top_family")
            if top_family in meta_f.get("families", []) or top_family in meta_g.get("families", []):
                comp_score += 0.10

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