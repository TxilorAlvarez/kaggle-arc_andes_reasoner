"""
Hypothesis ranker para ANDES REASONER.

Objetivo:
ordenar hipótesis válidas por una métrica más estructural:
- ajuste real sobre train
- compatibilidad con familias/subfamilias
- simplicidad
- historial
- control de sesgo hacia soluciones demasiado triviales
"""

from typing import List, Dict, Any, Optional
from src.solver_registry import get_solver_meta


def _overlap_count(a, b) -> int:
    return len(set(a or []) & set(b or []))


def _is_structurally_hard(profile: Dict[str, Any]) -> bool:
    return any([
        profile.get("any_dsl_candidate"),
        profile.get("any_correspondence_signal"),
        profile.get("any_translation_signal"),
        profile.get("any_recolor_correspondence_signal"),
        profile.get("any_mask_signal"),
        profile.get("any_projection_signal_in_input"),
        profile.get("any_projection_signal_in_output"),
        profile.get("component_change"),
        profile.get("all_output_smaller"),
        profile.get("all_output_larger"),
    ])


def _train_quality_score(hypothesis: Dict[str, Any]) -> float:
    """
    Score por ajuste real en train.
    Usa cualquier señal disponible sin romper compatibilidad.
    """
    score = 0.0

    train_hits = hypothesis.get("train_hits")
    train_total = hypothesis.get("train_total")
    train_score = hypothesis.get("train_score")
    exact_match_count = hypothesis.get("exact_match_count")

    if train_hits is not None and train_total:
        score += 1.2 * (train_hits / max(1, train_total))

    if train_score is not None:
        try:
            score += 0.8 * float(train_score)
        except Exception:
            pass

    if exact_match_count is not None and train_total:
        score += 0.8 * (exact_match_count / max(1, train_total))

    if hypothesis.get("train_passed", False):
        score += 1.5

    return score


def _base_rank_score(
    hypothesis: Dict[str, Any],
    profile: Dict[str, Any],
    routing: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
) -> float:
    solver_name = hypothesis.get("solver_name")
    meta = get_solver_meta(solver_name)

    solver_families = meta.get("families", [])
    solver_subfamilies = meta.get("subfamilies", [])

    profile_families = profile.get("families", [])
    profile_subfamilies = profile.get("subfamilies", [])

    top_family = routing.get("top_family")
    top_subfamily = routing.get("top_subfamily")

    score = 0.0

    # -------------------------------------------------
    # 0) Ajuste real en train (MUY IMPORTANTE)
    # -------------------------------------------------
    score += _train_quality_score(hypothesis)

    # -------------------------------------------------
    # 1) Base del registry
    # -------------------------------------------------
    score += meta.get("priority_base", 0.10)

    # -------------------------------------------------
    # 2) Match con top family / top subfamily
    # -------------------------------------------------
    if top_family in solver_families:
        score += 0.35

    if top_subfamily in solver_subfamilies:
        score += 0.25

    # -------------------------------------------------
    # 3) Match global con familias detectadas
    # -------------------------------------------------
    fam_overlap = _overlap_count(solver_families, profile_families)
    subfam_overlap = _overlap_count(solver_subfamilies, profile_subfamilies)

    score += min(0.24, 0.08 * fam_overlap)
    score += min(0.18, 0.06 * subfam_overlap)

    # -------------------------------------------------
    # 4) Simplicidad (penalización más fuerte)
    # -------------------------------------------------
    complexity = hypothesis.get("complexity", 1)
    score += max(-0.20, 0.25 - 0.10 * max(0, complexity - 1))

    # -------------------------------------------------
    # 5) Runtime
    # -------------------------------------------------
    runtime_ms = hypothesis.get("runtime_ms", 0.0)
    if runtime_ms <= 1:
        score += 0.06
    elif runtime_ms <= 5:
        score += 0.04
    elif runtime_ms <= 20:
        score += 0.02
    elif runtime_ms > 60:
        score -= 0.03

    # -------------------------------------------------
    # 6) Shape preserving bonus
    # -------------------------------------------------
    if profile.get("all_same_shape") and meta.get("preserves_shape"):
        score += 0.06

    # -------------------------------------------------
    # 7) Historial opcional
    # -------------------------------------------------
    if solver_stats:
        solver_hist = solver_stats.get("solver_success", {}).get(solver_name, {})
        score += 0.10 * solver_hist.get("win_rate", 0.0)
        score += 0.05 * solver_hist.get("valid_rate", 0.0)

    # -------------------------------------------------
    # 8) Ajuste estructural especial para tareas difíciles
    # -------------------------------------------------
    hard_task = _is_structurally_hard(profile)

    if hard_task:
        if "correspondence" in solver_families:
            score += 0.28
        if "dsl" in solver_families:
            score += 0.28
        if "mask" in solver_families:
            score += 0.18
        if "projection" in solver_families:
            score += 0.14
        if "object_relation" in solver_families:
            score += 0.12

    # -------------------------------------------------
    # 9) Penalización suave a color_mapping en tareas difíciles
    # -------------------------------------------------
    if hard_task and solver_name == "solve_by_color_mapping":
        score -= 0.20

    # -------------------------------------------------
    # 10) Penalización a composiciones largas
    # -------------------------------------------------
    if hypothesis.get("type") == "composition":
        score -= 0.05

    # -------------------------------------------------
    # 11) Segunda parte de composición
    # -------------------------------------------------
    solver_name_2 = hypothesis.get("solver_name_2")
    if solver_name_2:
        meta2 = get_solver_meta(solver_name_2)
        fams2 = meta2.get("families", [])
        subs2 = meta2.get("subfamilies", [])

        if top_family in fams2:
            score += 0.08
        if top_subfamily in subs2:
            score += 0.06

        score += min(0.10, 0.03 * _overlap_count(fams2, profile_families))
        score += min(0.08, 0.02 * _overlap_count(subs2, profile_subfamilies))

    return round(score, 6)


def rank_hypotheses(
    valid_hypotheses: List[Dict[str, Any]],
    profile: Dict[str, Any],
    routing: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    ranked = []

    for hyp in valid_hypotheses:
        if not hyp.get("train_passed", False):
            continue

        hyp = dict(hyp)
        hyp["rank_score"] = _base_rank_score(hyp, profile, routing, solver_stats)
        ranked.append(hyp)

    ranked.sort(
        key=lambda h: (
            h.get("rank_score", 0.0),
            h.get("train_hits", 0),
            -h.get("complexity", 1),
        ),
        reverse=True,
    )
    return ranked


def choose_diverse_second(
    ranked_hypotheses: List[Dict[str, Any]],
    min_score_gap: float = 0.05,
) -> Optional[Dict[str, Any]]:
    if len(ranked_hypotheses) < 2:
        return None

    best = ranked_hypotheses[0]
    best_solver = best.get("solver_name")
    best_meta = get_solver_meta(best_solver)
    best_kind = best_meta.get("kind")
    best_families = set(best_meta.get("families", []))
    best_score = best.get("rank_score", 0.0)

    for hyp in ranked_hypotheses[1:]:
        score = hyp.get("rank_score", 0.0)
        if best_score - score > 0.45:
            continue

        solver = hyp.get("solver_name")
        if solver == best_solver:
            continue

        meta = get_solver_meta(solver)
        kind = meta.get("kind")
        fams = set(meta.get("families", []))

        if kind != best_kind or fams != best_families:
            return hyp

    return ranked_hypotheses[1] if len(ranked_hypotheses) > 1 else None


def summarize_ranked(ranked_hypotheses: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    out = []
    for hyp in ranked_hypotheses[:top_k]:
        out.append({
            "type": hyp.get("type"),
            "solver_name": hyp.get("solver_name"),
            "solver_name_2": hyp.get("solver_name_2"),
            "rank_score": hyp.get("rank_score"),
            "runtime_ms": hyp.get("runtime_ms"),
            "complexity": hyp.get("complexity"),
            "train_hits": hyp.get("train_hits"),
            "train_total": hyp.get("train_total"),
        })
    return out