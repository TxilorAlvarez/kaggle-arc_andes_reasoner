# src/solver_stats.py
"""
Persistencia simple de estadísticas de solvers para Fase 11.

Objetivo:
guardar historial empírico de uso y éxito por solver/familia,
para mejorar routing y ranking con experiencia acumulada.
"""

import json
import os
from typing import Dict, Any, Optional
from src.solver_registry import get_solver_meta


DEFAULT_STATS_PATH = "artifacts/solver_stats.json"


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def default_solver_stats() -> Dict[str, Any]:
    return {
        "solver_success": {},
        "family_success": {},
        "meta": {
            "version": 1,
        },
    }


def load_solver_stats(path: str = DEFAULT_STATS_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return default_solver_stats()

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default_solver_stats()
        data.setdefault("solver_success", {})
        data.setdefault("family_success", {})
        data.setdefault("meta", {"version": 1})
        return data
    except Exception:
        return default_solver_stats()


def save_solver_stats(stats: Dict[str, Any], path: str = DEFAULT_STATS_PATH) -> None:
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)


def _ensure_solver_entry(stats: Dict[str, Any], solver_name: str) -> Dict[str, Any]:
    solver_success = stats.setdefault("solver_success", {})
    if solver_name not in solver_success:
        solver_success[solver_name] = {
            "tested": 0,
            "valid_on_train": 0,
            "won": 0,
            "runtime_ms_sum": 0.0,
            "valid_rate": 0.0,
            "win_rate": 0.0,
        }
    return solver_success[solver_name]


def _bump_family(stats: Dict[str, Any], family: str, delta: float = 1.0) -> None:
    fams = stats.setdefault("family_success", {})
    fams[family] = round(float(fams.get(family, 0.0)) + delta, 6)


def register_solver_attempt(
    stats: Dict[str, Any],
    solver_name: str,
    runtime_ms: float = 0.0,
    train_valid: bool = False,
    won: bool = False,
) -> Dict[str, Any]:
    """
    Registra que un solver fue probado.
    """
    entry = _ensure_solver_entry(stats, solver_name)
    entry["tested"] += 1
    entry["runtime_ms_sum"] += float(runtime_ms)

    if train_valid:
        entry["valid_on_train"] += 1

    if won:
        entry["won"] += 1

    entry["valid_rate"] = round(_safe_div(entry["valid_on_train"], entry["tested"]), 6)
    entry["win_rate"] = round(_safe_div(entry["won"], entry["tested"]), 6)

    # Actualizar familias si ganó
    if won:
        meta = get_solver_meta(solver_name)
        for fam in meta.get("families", []):
            _bump_family(stats, fam, 0.02)

    return stats


def register_hypothesis_result(
    stats: Dict[str, Any],
    hypothesis: Dict[str, Any],
    won: bool = False,
) -> Dict[str, Any]:
    """
    hypothesis esperado:
    {
        "solver_name": str,
        "solver_name_2": Optional[str],
        "runtime_ms": float,
        "train_passed": bool,
        "type": ...
    }
    """
    solver_name = hypothesis.get("solver_name")
    runtime_ms = float(hypothesis.get("runtime_ms", 0.0))
    train_valid = bool(hypothesis.get("train_passed", False))

    if solver_name:
        register_solver_attempt(
            stats,
            solver_name=solver_name,
            runtime_ms=runtime_ms,
            train_valid=train_valid,
            won=won,
        )

    solver_name_2 = hypothesis.get("solver_name_2")
    if solver_name_2:
        register_solver_attempt(
            stats,
            solver_name=solver_name_2,
            runtime_ms=runtime_ms / 2.0,
            train_valid=train_valid,
            won=False,
        )

    return stats


def get_solver_history(stats: Dict[str, Any], solver_name: str) -> Dict[str, Any]:
    return stats.get("solver_success", {}).get(
        solver_name,
        {
            "tested": 0,
            "valid_on_train": 0,
            "won": 0,
            "runtime_ms_sum": 0.0,
            "valid_rate": 0.0,
            "win_rate": 0.0,
        },
    )


def summarize_solver_stats(stats: Dict[str, Any], top_k: int = 10) -> Dict[str, Any]:
    solver_items = list(stats.get("solver_success", {}).items())

    by_win_rate = sorted(
        solver_items,
        key=lambda kv: (kv[1].get("win_rate", 0.0), kv[1].get("won", 0)),
        reverse=True,
    )[:top_k]

    by_valid_rate = sorted(
        solver_items,
        key=lambda kv: (kv[1].get("valid_rate", 0.0), kv[1].get("valid_on_train", 0)),
        reverse=True,
    )[:top_k]

    by_usage = sorted(
        solver_items,
        key=lambda kv: kv[1].get("tested", 0),
        reverse=True,
    )[:top_k]

    return {
        "top_win_rate": by_win_rate,
        "top_valid_rate": by_valid_rate,
        "top_usage": by_usage,
        "family_success": stats.get("family_success", {}),
    }