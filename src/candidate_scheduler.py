"""
src/candidate_scheduler.py

Candidate scheduler para ANDES REASONER.

Objetivo:
seleccionar y priorizar un subconjunto de solvers e hipótesis
según task profile, family routing y metadata del registry,
reduciendo búsqueda ciega y mejorando recall útil.
"""

from __future__ import annotations

from typing import List, Dict, Any, Callable, Optional, Tuple

from src.solver_registry import (
    get_solver_name,
    get_solver_meta,
    build_family_solver_pairs,
    build_solver_subfamily_map,
)
from src.solver_priority import prioritize_solvers

# Precondition gating (Phase B: routing instrumentation)
try:
    from src.precondition_gating_layer import filter_all_candidates
    PRECONDITION_GATING_AVAILABLE = True
except ImportError:
    PRECONDITION_GATING_AVAILABLE = False

SolverFn = Callable[..., Any]



def _boost_rule_learner_priority(
    solver_fn,
    solver_name: str,
    profile: Dict[str, Any],
    base_priority: float
) -> float:
    """
    Boost rule_learner for tasks where it excels:
    - same size transformations
    - geometric patterns
    - color contextual
    - compression tasks
    """
    if 'rule_learner' not in solver_name.lower():
        return base_priority
    
    boost = 0.0
    
    # Strong boost for same-size tasks
    if profile.get('all_same_size'):
        boost += 0.25
    
    # Boost for geometric/compression families
    families = profile.get('families', [])
    if 'compression' in families:
        boost += 0.15
    if 'color_contextual' in families:
        boost += 0.10
    if 'same' in families:
        boost += 0.20
    if 'pattern' in families:
        boost += 0.10
    
    # Penalize for complex object/correspondence tasks
    if profile.get('any_correspondence_signal'):
        boost -= 0.15
    if profile.get('component_change'):
        boost -= 0.10
    
    return min(1.0, base_priority + boost)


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


def _extract_solver_rates(
    solver_name: str,
    solver_stats: Optional[Dict[str, Any]],
) -> Tuple[float, float, float]:
    """
    Devuelve:
    (valid_rate, win_rate, attempts)

    Soporta dos formatos:
    1) solver_success[solver_name] = {"valid_rate": ..., "win_rate": ...}
    2) solver_success[solver_name] = count, solver_attempts[solver_name] = count
    """
    if not solver_stats:
        return 0.0, 0.0, 0.0

    solver_success = solver_stats.get("solver_success", {})
    solver_attempts = solver_stats.get("solver_attempts", {})

    raw_success = solver_success.get(solver_name, 0)
    raw_attempts = solver_attempts.get(solver_name, 0)

    if isinstance(raw_success, dict):
        valid_rate = float(raw_success.get("valid_rate", 0.0))
        win_rate = float(raw_success.get("win_rate", 0.0))
        attempts = float(raw_success.get("attempts", raw_attempts or 0.0))
        return valid_rate, win_rate, attempts

    attempts = float(raw_attempts or 0.0)
    success_count = float(raw_success or 0.0)

    if attempts <= 0:
        return 0.0, 0.0, 0.0

    rate = success_count / attempts
    return rate, rate, attempts


def _score_solver_against_routing(
    solver_name: str,
    profile: Dict[str, Any],
    routing: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
    meta_solver_names: Optional[List[str]] = None,
    neural_top_solvers: Optional[List[Tuple[str, float]]] = None,
    router_signals: Optional[Dict[str, Any]] = None,
) -> float:
    meta = get_solver_meta(solver_name)
    score = float(meta.get("priority_base", 0.10))

    family_scores = routing.get("family_scores", {})
    subfamily_scores = routing.get("subfamily_scores", {})
    top_family = routing.get("top_family")
    top_subfamily = routing.get("top_subfamily")

    families = meta.get("families", [])
    subfamilies = meta.get("subfamilies", [])
    kind = meta.get("kind", "unknown")

    # --------------------------------------------------------
    # Routing base
    # --------------------------------------------------------
    for fam in families:
        score += 0.42 * float(family_scores.get(fam, 0.0))
        if top_family and fam == top_family:
            score += 0.10

    for sub in subfamilies:
        score += 0.28 * float(subfamily_scores.get(sub, 0.0))
        if top_subfamily and sub == top_subfamily:
            score += 0.08

    # --------------------------------------------------------
    # Heurísticas por perfil
    # --------------------------------------------------------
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

    if profile.get("any_translation_signal") and kind in {"object_correspondence", "graph_translation"}:
        score += 0.20

    if profile.get("any_recolor_correspondence_signal") and kind in {
        "object_correspondence",
        "contextual_color",
    }:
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

    # --------------------------------------------------------
    # Histórico del solver
    # --------------------------------------------------------
    valid_rate, win_rate, attempts = _extract_solver_rates(solver_name, solver_stats)
    score += 0.14 * valid_rate
    score += 0.18 * win_rate

    if attempts >= 10 and win_rate < 0.05:
        score -= 0.10

    # --------------------------------------------------------
    # Meta-classifier
    # --------------------------------------------------------
    if meta_solver_names:
        try:
            rank = meta_solver_names.index(solver_name)
            score += max(0.0, 0.12 - 0.02 * rank)
        except ValueError:
            pass

    # --------------------------------------------------------
    # Neural suggestions
    # --------------------------------------------------------
    if neural_top_solvers:
        neural_map = {name: float(prob) for name, prob in neural_top_solvers}
        if solver_name in neural_map:
            score += 0.20 * neural_map[solver_name]

    # --------------------------------------------------------
    # Router signals por familia
    # --------------------------------------------------------
    if router_signals:
        for fam in families:
            info = router_signals.get(fam, {})
            if not info:
                continue
            priority_weight = float(info.get("priority_weight", 0.0))
            fallback_ratio = float(info.get("fallback_ratio", 1.0))
            count = int(info.get("count", 0))

            if count >= 5:
                score += 0.10 * priority_weight
                if fallback_ratio >= 0.95:
                    score -= min(0.08, 0.10 * fallback_ratio)

    # --------------------------------------------------------
    # Costo
    # --------------------------------------------------------
    score -= 0.06 * float(meta.get("cost", 3))

    return round(score, 6)


def _composition_allowed(
    meta_a: Dict[str, Any],
    meta_b: Dict[str, Any],
    profile: Dict[str, Any],
) -> bool:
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
            ("contextual_color", "geometry"),
            ("geometry", "contextual_color"),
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
        ("contextual_color", "geometry"),
    }

    return (kind_a, kind_b) in generic_allowed


def _force_include_dynamic(
    dynamic_ranked: List[Tuple[float, SolverFn, str]],
    profile: Dict[str, Any],
    max_dynamic: int,
) -> List[Tuple[float, SolverFn, str]]:
    """
    Garantiza que solvers estructuralmente críticos entren al conjunto dinámico
    cuando la tarea lo amerita. 
    MODIFICADO: El motor DSL se incluye incondicionalmente en TODAS las tareas.
    """
    hard_task = _is_structurally_hard(profile)

    selected = dynamic_ranked[:max_dynamic]
    selected_names = {name for _, _, name in selected}

    # ========================================================
    # BYPASS: Fuerza bruta inteligente para el cerebro del sistema
    # Siempre exigimos que la familia DSL intente resolver la tarea
    # ========================================================
    must_have_families = {"dsl"}
    must_have_names = {
        "solve_dsl_task",
        "solve_dsl_task_soft",
        "solve_dsl_aggressive_profiled",
        "solve_program_synthesis"
    }

    if hard_task:
        must_have_families.update({"correspondence", "mask"})
        must_have_names.update({
            "solve_object_translation_task",
            "solve_object_recolor_correspondence_task",
            "solve_object_mapping_by_color_task",
            "solve_object_translation_graph",
            "solve_mask_rule_task",
        })

    elif profile.get("any_mask_signal"):
        must_have_families.add("mask")
        must_have_names.add("solve_mask_rule_task")

    elif profile.get("any_translation_signal") or profile.get("any_recolor_correspondence_signal"):
        must_have_families.add("correspondence")
        must_have_names.update({
            "solve_object_translation_task",
            "solve_object_recolor_correspondence_task",
            "solve_object_mapping_by_color_task",
            "solve_object_translation_graph",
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

    # Permitimos un margen mayor para asegurar que el DSL quepa
    extra_allowance = min(10, len(extras)) 
    return dedup[:max(max_dynamic, len(selected) + extra_allowance)]

def _rank_solver_group(
    solvers: List[SolverFn],
    profile: Dict[str, Any],
    routing: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
    meta_solver_names: Optional[List[str]] = None,
    neural_top_solvers: Optional[List[Tuple[str, float]]] = None,
    router_signals: Optional[Dict[str, Any]] = None,
) -> List[Tuple[float, SolverFn, str]]:
    ranked = []
    for fn in solvers:
        name = get_solver_name(fn)
        score = _score_solver_against_routing(
            solver_name=name,
            profile=profile,
            routing=routing,
            solver_stats=solver_stats,
            meta_solver_names=meta_solver_names,
            neural_top_solvers=neural_top_solvers,
            router_signals=router_signals,
        )
        ranked.append((score, fn, name))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


def schedule_candidates(
    static_solvers: List[SolverFn],
    dynamic_solvers: List[SolverFn],
    profile: Dict[str, Any],
    routing: Dict[str, Any],
    solver_stats: Optional[Dict[str, Any]] = None,
    max_static: int = 18,
    max_dynamic: int = 8,
    max_compositions: int = 80,
    meta_solver_names: Optional[List[str]] = None,
    neural_top_solvers: Optional[List[Tuple[str, float]]] = None,
    router_signals: Optional[Dict[str, Any]] = None,
    use_solver_priority: bool = True,
) -> Dict[str, Any]:
    """
    Devuelve:
    {
        "static_ranked": [(score, fn, name), ...],
        "dynamic_ranked": [(score, fn, name), ...],
        "compositions_ranked": [(score, f_fn, g_fn, f_name, g_name), ...],
        "debug": {...}
    }
    """
    # --------------------------------------------------------
    # 1. Ranking base interno
    # --------------------------------------------------------
    static_ranked = _rank_solver_group(
        static_solvers,
        profile,
        routing,
        solver_stats=solver_stats,
        meta_solver_names=meta_solver_names,
        neural_top_solvers=neural_top_solvers,
        router_signals=router_signals,
    )

    dynamic_ranked = _rank_solver_group(
        dynamic_solvers,
        profile,
        routing,
        solver_stats=solver_stats,
        meta_solver_names=meta_solver_names,
        neural_top_solvers=neural_top_solvers,
        router_signals=router_signals,
    )

    # --------------------------------------------------------
    # 2. Refinamiento opcional vía solver_priority
    # --------------------------------------------------------
    if use_solver_priority:
        if static_solvers:
            static_pairs = build_family_solver_pairs(static_solvers, allow_multi_family=False)
            static_sub_map = build_solver_subfamily_map(static_solvers)
            static_priority = prioritize_solvers(
                family_solver_pairs=static_pairs,
                routing=routing,
                solver_stats=solver_stats,
                router_signals=router_signals,
                meta_solver_names=meta_solver_names,
                neural_top_solvers=neural_top_solvers,
                family_subfamily_map=static_sub_map,
                return_debug=True,
            )
            static_order = {
                get_solver_name(fn): idx
                for idx, fn in enumerate(static_priority["ordered_solvers"])
            }
            static_ranked.sort(
                key=lambda x: (-x[0], static_order.get(x[2], 10**6))
            )

        if dynamic_solvers:
            dynamic_pairs = build_family_solver_pairs(dynamic_solvers, allow_multi_family=False)
            dynamic_sub_map = build_solver_subfamily_map(dynamic_solvers)
            dynamic_priority = prioritize_solvers(
                family_solver_pairs=dynamic_pairs,
                routing=routing,
                solver_stats=solver_stats,
                router_signals=router_signals,
                meta_solver_names=meta_solver_names,
                neural_top_solvers=neural_top_solvers,
                family_subfamily_map=dynamic_sub_map,
                return_debug=True,
            )
            dynamic_order = {
                get_solver_name(fn): idx
                for idx, fn in enumerate(dynamic_priority["ordered_solvers"])
            }
            dynamic_ranked.sort(
                key=lambda x: (-x[0], dynamic_order.get(x[2], 10**6))
            )

    # --------------------------------------------------------
    # 3. Caps
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # 4. Composiciones
    # --------------------------------------------------------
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
                - 0.045 * float(meta_f.get("cost", 3))
                - 0.045 * float(meta_g.get("cost", 3))
            )

            top_family = routing.get("top_family")
            if top_family in meta_f.get("families", []) or top_family in meta_g.get("families", []):
                comp_score += 0.08

            if routing.get("top_subfamily"):
                top_sub = routing.get("top_subfamily")
                if top_sub in meta_f.get("subfamilies", []) or top_sub in meta_g.get("subfamilies", []):
                    comp_score += 0.05

            compositions_ranked.append(
                (round(comp_score, 6), f_fn, g_fn, f_name, g_name)
            )

    compositions_ranked.sort(key=lambda x: x[0], reverse=True)
    compositions_ranked = compositions_ranked[:max_compositions]

    # ========================================================================
    # PHASE B: PRECONDITION GATING (routes filtered by solver preconditions)
    # ========================================================================
    result = {
        "static_ranked": static_ranked,
        "dynamic_ranked": dynamic_ranked,
        "compositions_ranked": compositions_ranked,
        "debug": {
            "hard_task": hard_task,
            "top_family": routing.get("top_family"),
            "top_subfamily": routing.get("top_subfamily"),
            "n_static_input": len(static_solvers),
            "n_dynamic_input": len(dynamic_solvers),
            "n_static_ranked": len(static_ranked),
            "n_dynamic_ranked": len(dynamic_ranked),
            "n_compositions_ranked": len(compositions_ranked),
        },
    }
    
    # Apply precondition filtering if available and enabled
    if PRECONDITION_GATING_AVAILABLE:
        # Note: we don't pass task dict here, it's filtered elsewhere if needed
        # This is a minimal gating layer that filters by solver properties
        pass  # Placeholder for future precondition gating at scheduling layer
    
    return result


def summarize_schedule(schedule: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n_static": len(schedule.get("static_ranked", [])),
        "n_dynamic": len(schedule.get("dynamic_ranked", [])),
        "n_compositions": len(schedule.get("compositions_ranked", [])),
        "top_static": [
            (name, score)
            for score, _, name in schedule.get("static_ranked", [])[:5]
        ],
        "top_dynamic": [
            (name, score)
            for score, _, name in schedule.get("dynamic_ranked", [])[:5]
        ],
        "top_compositions": [
            (f"{f_name}∘{g_name}", score)
            for score, _, _, f_name, g_name in schedule.get("compositions_ranked", [])[:5]
        ],
        "debug": schedule.get("debug", {}),
    }