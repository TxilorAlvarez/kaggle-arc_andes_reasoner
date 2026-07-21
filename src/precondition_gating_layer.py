"""
src/precondition_gating_layer.py

Capa de filtrado de precondiciones.

Esta capa se interpone entre el scheduler y la ejecución para:
1. Aplicar filtros simples de precondiciones
2. Instrumentar las decisiones (logging)
3. Permitir habilitar/deshabilitar fácilmente

NO modifica la lógica del router, solo filtra candidatos incompatibles.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any, Optional, Callable
import sys

from src.precondition_checks import check_precondition, get_precondition_info
from src.router_instrumentation import get_router_instrument, RouterInstrument

sys.path.insert(0, ".")

# Toggle precondition gating
ENABLE_PRECONDITION_GATING = True
ENABLE_GATING_INSTRUMENTATION = True


def filter_candidates_by_preconditions(
    ranked_candidates: List[Tuple[float, Any, str]],  # (score, solver_fn, solver_name)
    task: Dict[str, Any],
    family: str = "unknown",
    instrument: Optional[RouterInstrument] = None,
    verbose: bool = False,
) -> List[Tuple[float, Any, str]]:
    """
    Filter out solvers whose preconditions are not met by the task.
    
    Args:
        ranked_candidates: List of (score, solver_fn, solver_name) tuples
        task: Task dict
        family: Family name for logging
        instrument: Optional RouterInstrument for recording decisions
        verbose: If True, print filtering decisions
    
    Returns:
        Filtered list of candidates
    """
    
    if not ENABLE_PRECONDITION_GATING:
        return ranked_candidates
    
    filtered = []
    skipped = []
    
    for score, solver_fn, solver_name in ranked_candidates:
        passes, reason = check_precondition(solver_name, task)
        
        if instrument:
            instrument.record_solver_evaluation(
                solver_name=solver_name,
                passed_precondition=passes,
                precondition_reason=reason,
                score=score,
                selected=False,
            )
        
        if passes:
            filtered.append((score, solver_fn, solver_name))
        else:
            skipped.append((solver_name, reason))
            if verbose:
                info = get_precondition_info(solver_name)
                precond_name = info["name"] if info else "unknown"
                print(f"  ⚠️ Skipped {solver_name:40s} ({precond_name:20s}, {reason})")
    
    return filtered


def filter_all_candidates(
    candidates: Dict[str, List[Tuple[float, Any, str]]],
    task: Dict[str, Any],
    family: str = "unknown",
    verbose: bool = False,
) -> Dict[str, List[Tuple[float, Any, str]]]:
    """
    Apply precondition filtering to all candidate lists (static, dynamic, compositions).
    
    Args:
        candidates: Dict with keys "static_ranked", "dynamic_ranked", "compositions_ranked"
        task: Task dict
        family: Family name for logging
        verbose: If True, print decisions
    
    Returns:
        Dict with same structure but filtered lists
    """
    
    if not ENABLE_PRECONDITION_GATING:
        return candidates
    
    instrument = None
    if ENABLE_GATING_INSTRUMENTATION:
        instrument = get_router_instrument()
        task_id = task.get("id", "unknown")
        static_names = [name for _, _, name in candidates.get("static_ranked", [])]
        dynamic_names = [name for _, _, name in candidates.get("dynamic_ranked", [])]
        all_names = static_names + dynamic_names
        instrument.record_task_start(task_id, family, all_names)
    
    filtered = {}
    
    # Filter static
    if "static_ranked" in candidates:
        filtered["static_ranked"] = filter_candidates_by_preconditions(
            candidates["static_ranked"],
            task,
            family,
            instrument,
            verbose,
        )
    
    # Filter dynamic
    if "dynamic_ranked" in candidates:
        filtered["dynamic_ranked"] = filter_candidates_by_preconditions(
            candidates["dynamic_ranked"],
            task,
            family,
            instrument,
            verbose,
        )
    
    # Note: compositions are more complex (involving pairs) so we skip filtering
    # for now. They will naturally fail if their component solvers fail.
    if "compositions_ranked" in candidates:
        filtered["compositions_ranked"] = candidates["compositions_ranked"]
    
    if instrument:
        # Record what solver was actually selected (if any)
        selected = None
        if filtered.get("dynamic_ranked"):
            selected = filtered["dynamic_ranked"][0][2]
        elif filtered.get("static_ranked"):
            selected = filtered["static_ranked"][0][2]
        instrument.record_task_end(selected)
    
    return filtered


def apply_precondition_gating(
    candidates: Dict[str, List[Tuple[float, Any, str]]],
    task: Dict[str, Any],
    family: str = "unknown",
    verbose: bool = False,
) -> Tuple[Dict[str, List[Tuple[float, Any, str]]], int, int]:
    """
    Apply precondition gating and return filtered candidates + statistics.
    
    Returns:
        (filtered_candidates, filtered_count, total_count)
    """
    
    total_before = len(candidates.get("dynamic_ranked", [])) + len(candidates.get("static_ranked", []))
    
    filtered = filter_all_candidates(candidates, task, family, verbose)
    
    total_after = len(filtered.get("dynamic_ranked", [])) + len(filtered.get("static_ranked", []))
    
    return filtered, total_before - total_after, total_before


def save_gating_instrument():
    """Save instrumentation to file."""
    if ENABLE_GATING_INSTRUMENTATION:
        instrument = get_router_instrument()
        instrument.save()
        print(f"✅ Routing decisions saved to {instrument.output_path}")
