"""
src/solver_priority.py

Solver priority para ARC Andes Reasoner.

Objetivo:
ordenar solvers dinámicos/estáticos usando:
- ranking de familias
- ranking de subfamilias
- señales históricas (router_signals / solver_stats)
- meta-classifier
- neural router
- evidencia directa por solver

Entrada típica:
- routed_families / routing dict desde family_router.py
- family_solver_pairs: [(family_name, solver_fn), ...]

Salida:
- lista de solver_fn ordenados por prioridad
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple, Callable, Dict, Any, Optional


def _safe_load_json(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _solver_name(solver_fn: Callable) -> str:
    return getattr(solver_fn, "__name__", repr(solver_fn))


def _build_family_rank_map(routed_families: List[str]) -> Dict[str, int]:
    return {family: idx for idx, family in enumerate(routed_families)}


def _build_score_map_from_ranked(ranked_items: List[Tuple[str, float]]) -> Dict[str, float]:
    return {name: float(score) for name, score in ranked_items}


def _normalize_score(x: float, max_value: float = 1.0) -> float:
    if max_value <= 0:
        return 0.0
    return max(0.0, min(1.0, x / max_value))


def _extract_solver_rates(
    solver_name: str,
    solver_success: Dict[str, Any],
    solver_attempts: Dict[str, Any],
) -> Tuple[float, float, float]:
    """
    Extrae (valid_rate, win_rate, attempts) de forma segura.

    Soporta dos formatos:
    1) solver_success[name] = {"valid_rate": ..., "win_rate": ..., "attempts": ...}
    2) solver_success[name] = count (int/float), solver_attempts[name] = count
    """
    raw_success = solver_success.get(solver_name, 0)
    raw_attempts = solver_attempts.get(solver_name, 0)

    # Formato dict (nuevo)
    if isinstance(raw_success, dict):
        valid_rate = float(raw_success.get("valid_rate", 0.0) or 0.0)
        win_rate = float(raw_success.get("win_rate", 0.0) or 0.0)
        attempts = float(raw_success.get("attempts", raw_attempts or 0.0) or 0.0)
        return valid_rate, win_rate, attempts

    # Formato numérico (legacy)
    attempts = float(raw_attempts or 0.0)
    success_count = float(raw_success or 0.0)

    if attempts <= 0:
        return 0.0, 0.0, 0.0

    rate = success_count / attempts
    return rate, rate, attempts


def prioritize_dynamic_solvers(
    routed_families: List[str],
    family_solver_pairs: List[Tuple[str, Callable]],
) -> List[Callable]:
    """
    Compatibilidad hacia atrás.
    Orden simple por familia.
    """
    family_rank = _build_family_rank_map(routed_families)
    default_rank = len(routed_families) + 100

    ordered_pairs = sorted(
        family_solver_pairs,
        key=lambda pair: family_rank.get(pair[0], default_rank)
    )
    return [solver_fn for _, solver_fn in ordered_pairs]


def prioritize_solvers(
    family_solver_pairs: List[Tuple[str, Callable]],
    routing: Optional[Dict[str, Any]] = None,
    solver_stats: Optional[Dict[str, Any]] = None,
    router_signals: Optional[Dict[str, Any]] = None,
    router_signals_path: Optional[str] = "artifacts/router_signals.json",
    meta_solver_names: Optional[List[str]] = None,
    neural_top_solvers: Optional[List[Tuple[str, float]]] = None,
    family_subfamily_map: Optional[Dict[str, str]] = None,
    static_solver_bonus: float = 0.03,
    dynamic_solver_bonus: float = 0.00,
    return_debug: bool = False,
) -> Any:
    """
    Prioriza solvers combinando múltiples señales.

    Parámetros:
    - family_solver_pairs:
        lista de (family_name, solver_fn)

    - routing:
        salida de family_router.route_families(...)

    - solver_stats:
        stats opcionales, por ejemplo:
        {
            "family_success": {...},
            "solver_success": {...},
            "solver_attempts": {...},
            "solver_type": {"solver_name": "static"|"dynamic"|...}
        }

    - router_signals:
        salida de failure_clusters.build_router_signals(...)
        o cargada desde artifacts/router_signals.json

    - meta_solver_names:
        lista ordenada de solver names sugeridos por MetaClassifier

    - neural_top_solvers:
        lista tipo [("solver_name", prob), ...]

    - family_subfamily_map:
        opcional: {"solver_name": "subfamily_name"}

    Salida:
    - lista de solver_fn
    o si return_debug=True:
    - {
        "ordered_solvers": [...],
        "debug_rows": [...]
      }
    """
    routing = routing or {}
    solver_stats = solver_stats or {}
    loaded_router_signals = router_signals or _safe_load_json(router_signals_path)
    family_subfamily_map = family_subfamily_map or {}

    ranked_families = routing.get("ranked_families", [])
    family_scores = routing.get("family_scores", {})
    subfamily_scores = routing.get("subfamily_scores", {})
    top_subfamily = routing.get("top_subfamily")

    family_rank_map = {fam: idx for idx, (fam, _) in enumerate(ranked_families)}
    default_family_rank = len(ranked_families) + 100

    solver_success = solver_stats.get("solver_success", {})
    solver_attempts = solver_stats.get("solver_attempts", {})
    solver_type_map = solver_stats.get("solver_type", {})
    family_success = solver_stats.get("family_success", {})

    meta_rank_map: Dict[str, int] = {}
    if meta_solver_names:
        meta_rank_map = {name: idx for idx, name in enumerate(meta_solver_names)}

    neural_solver_map: Dict[str, float] = {}
    if neural_top_solvers:
        neural_solver_map = {name: float(score) for name, score in neural_top_solvers}

    debug_rows: List[Dict[str, Any]] = []

    scored_pairs = []

    for family_name, solver_fn in family_solver_pairs:
        solver_name = _solver_name(solver_fn)

        total_score = 0.0
        reasons: List[str] = []

        # ----------------------------------------------------
        # 1. Score por familia desde routing
        # ----------------------------------------------------
        fam_score = float(family_scores.get(family_name, 0.0))
        total_score += 0.45 * fam_score
        reasons.append(f"family_score[{family_name}]={fam_score:.4f} * 0.45")

        # Bonus por ranking explícito de familia
        fam_rank = family_rank_map.get(family_name, default_family_rank)
        if fam_rank < default_family_rank:
            rank_bonus = max(0.0, 0.20 - 0.03 * fam_rank)
            total_score += rank_bonus
            reasons.append(f"family_rank_bonus(rank={fam_rank})=+{rank_bonus:.4f}")

        # ----------------------------------------------------
        # 2. Subfamilia
        # ----------------------------------------------------
        solver_subfamily = family_subfamily_map.get(solver_name)
        if solver_subfamily:
            sub_score = float(subfamily_scores.get(solver_subfamily, 0.0))
            total_score += 0.15 * sub_score
            reasons.append(f"subfamily_score[{solver_subfamily}]={sub_score:.4f} * 0.15")

            if top_subfamily and solver_subfamily == top_subfamily:
                total_score += 0.08
                reasons.append(f"top_subfamily_match[{solver_subfamily}]=+0.0800")

        # ----------------------------------------------------
        # 3. Historial por familia y solver (CORREGIDO)
        # ----------------------------------------------------
        # Family history
        raw_fam_hist = family_success.get(family_name, 0.0)
        if isinstance(raw_fam_hist, dict):
            fam_hist = float(raw_fam_hist.get("win_rate", 0.0) or 0.0)
        else:
            fam_hist = float(raw_fam_hist or 0.0)

        if fam_hist > 0:
            hist_boost = min(0.10, fam_hist)
            total_score += hist_boost
            reasons.append(f"family_success[{family_name}]=+{hist_boost:.4f}")

        # Solver history (usando extractor seguro)
        valid_rate, win_rate, attempts = _extract_solver_rates(
            solver_name, solver_success, solver_attempts
        )

        if attempts > 0:
            # Usar win_rate como señal principal, valid_rate como secundaria
            solver_hist_boost = 0.12 * win_rate + 0.06 * valid_rate
            total_score += solver_hist_boost
            reasons.append(
                f"solver_rates[{solver_name}] win={win_rate:.4f} valid={valid_rate:.4f} "
                f"attempts={attempts:.0f} -> +{solver_hist_boost:.4f}"
            )

            # Penaliza solvers muy intentados pero con baja tasa
            if attempts >= 10 and win_rate < 0.05:
                penalty = 0.08
                total_score -= penalty
                reasons.append(
                    f"low_success_penalty[{solver_name}] attempts={attempts:.0f}, "
                    f"win_rate={win_rate:.4f} -> -{penalty:.4f}"
                )

        # ----------------------------------------------------
        # 4. Router signals desde failure_clusters
        # ----------------------------------------------------
        family_signal = loaded_router_signals.get(family_name, {})
        if family_signal:
            priority_weight = float(family_signal.get("priority_weight", 0.0))
            fallback_ratio = float(family_signal.get("fallback_ratio", 1.0))
            count = int(family_signal.get("count", 0))

            if count >= 5:
                signal_boost = 0.12 * priority_weight
                total_score += signal_boost
                reasons.append(
                    f"router_signal_priority[{family_name}]={priority_weight:.4f} * 0.12"
                )

                if fallback_ratio >= 0.80:
                    penalty = min(0.10, 0.12 * fallback_ratio)
                    total_score -= penalty
                    reasons.append(
                        f"router_signal_fallback_penalty[{family_name}]={fallback_ratio:.4f} -> -{penalty:.4f}"
                    )

        # ----------------------------------------------------
        # 5. Meta-classifier: ranking por nombre de solver
        # ----------------------------------------------------
        if meta_rank_map and solver_name in meta_rank_map:
            rank = meta_rank_map[solver_name]
            boost = max(0.0, 0.12 - 0.02 * rank)
            total_score += boost
            reasons.append(f"meta_rank[{solver_name}]={rank} -> +{boost:.4f}")

        # ----------------------------------------------------
        # 6. Neural router: top solvers
        # ----------------------------------------------------
        if solver_name in neural_solver_map:
            prob = neural_solver_map[solver_name]
            boost = 0.20 * prob
            total_score += boost
            reasons.append(f"neural_solver_prob[{solver_name}]={prob:.4f} * 0.20")

        # ----------------------------------------------------
        # 7. Tipo de solver
        # ----------------------------------------------------
        solver_type = solver_type_map.get(solver_name, None)
        if solver_type == "static":
            total_score += static_solver_bonus
            reasons.append(f"static_solver_bonus=+{static_solver_bonus:.4f}")
        elif solver_type == "dynamic":
            total_score += dynamic_solver_bonus
            reasons.append(f"dynamic_solver_bonus=+{dynamic_solver_bonus:.4f}")

        scored_pairs.append((total_score, family_name, solver_fn, solver_name, reasons))

        debug_rows.append({
            "solver_name": solver_name,
            "family_name": family_name,
            "total_score": round(total_score, 6),
            "reasons": reasons,
        })

    scored_pairs.sort(key=lambda x: x[0], reverse=True)
    ordered_solvers = [solver_fn for _, _, solver_fn, _, _ in scored_pairs]

    if return_debug:
        debug_rows = sorted(debug_rows, key=lambda row: row["total_score"], reverse=True)
        return {
            "ordered_solvers": ordered_solvers,
            "debug_rows": debug_rows,
        }

    return ordered_solvers


def build_family_solver_pairs_from_registry_items(
    registry_items: List[Dict[str, Any]]
) -> List[Tuple[str, Callable]]:
    """
    Helper opcional si tu solver_registry expone items tipo:
        {"name": ..., "family": ..., "solver": fn, ...}
    """
    pairs: List[Tuple[str, Callable]] = []
    for item in registry_items:
        family = item.get("family")
        solver_fn = item.get("solver")
        if family is None or solver_fn is None:
            continue
        pairs.append((family, solver_fn))
    return pairs


def build_solver_subfamily_map_from_registry_items(
    registry_items: List[Dict[str, Any]]
) -> Dict[str, str]:
    """
    Helper opcional si tu solver_registry expone items con:
        {"name": ..., "subfamily": ..., "solver": fn}
    """
    mapping: Dict[str, str] = {}
    for item in registry_items:
        solver_fn = item.get("solver")
        subfamily = item.get("subfamily")
        if solver_fn is None or subfamily is None:
            continue
        mapping[_solver_name(solver_fn)] = subfamily
    return mapping
