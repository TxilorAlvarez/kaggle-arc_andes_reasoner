"""
src/solver_stats.py

Persistencia de estadísticas de solvers.

Objetivo:
guardar historial empírico de uso y éxito por solver/familia/subfamilia,
para mejorar routing, ranking, scheduling y análisis posterior.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Any, Optional, List

from src.solver_registry import get_solver_meta


DEFAULT_STATS_PATH = "artifacts/solver_stats.json"
STATS_VERSION = 2


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _default_bucket() -> Dict[str, Any]:
    return {
        "tested": 0,
        "valid_on_train": 0,
        "won": 0,
        "runtime_ms_sum": 0.0,
        "avg_runtime_ms": 0.0,
        "valid_rate": 0.0,
        "win_rate": 0.0,
    }


def default_solver_stats() -> Dict[str, Any]:
    return {
        "solver_success": {},
        "solver_attempts": {},
        "family_stats": {},
        "subfamily_stats": {},
        "family_success": {},   # compatibilidad: family -> win_rate
        "solver_type": {},      # solver_name -> mode
        "solver_kind": {},      # solver_name -> kind
        "meta": {
            "version": STATS_VERSION,
        },
    }


def _recompute_bucket_rates(bucket: Dict[str, Any]) -> None:
    tested = int(bucket.get("tested", 0))
    valid_on_train = int(bucket.get("valid_on_train", 0))
    won = int(bucket.get("won", 0))
    runtime_ms_sum = float(bucket.get("runtime_ms_sum", 0.0))

    bucket["valid_rate"] = round(_safe_div(valid_on_train, tested), 6)
    bucket["win_rate"] = round(_safe_div(won, tested), 6)
    bucket["avg_runtime_ms"] = round(_safe_div(runtime_ms_sum, tested), 6)


def _ensure_stats_schema(stats: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(stats, dict):
        return default_solver_stats()

    stats.setdefault("solver_success", {})
    stats.setdefault("solver_attempts", {})
    stats.setdefault("family_stats", {})
    stats.setdefault("subfamily_stats", {})
    stats.setdefault("family_success", {})
    stats.setdefault("solver_type", {})
    stats.setdefault("solver_kind", {})
    stats.setdefault("meta", {"version": STATS_VERSION})

    # Migración ligera desde v1
    if stats["meta"].get("version", 1) < 2:
        stats["meta"]["version"] = STATS_VERSION

    # Asegurar shape de solver buckets
    for solver_name, bucket in list(stats.get("solver_success", {}).items()):
        if not isinstance(bucket, dict):
            stats["solver_success"][solver_name] = _default_bucket()
            continue
        for k, v in _default_bucket().items():
            bucket.setdefault(k, v)
        _recompute_bucket_rates(bucket)
        stats["solver_attempts"][solver_name] = int(bucket.get("tested", 0))

    # Asegurar family buckets
    for family_name, bucket in list(stats.get("family_stats", {}).items()):
        if not isinstance(bucket, dict):
            stats["family_stats"][family_name] = _default_bucket()
            continue
        for k, v in _default_bucket().items():
            bucket.setdefault(k, v)
        _recompute_bucket_rates(bucket)

    # Asegurar subfamily buckets
    for subfamily_name, bucket in list(stats.get("subfamily_stats", {}).items()):
        if not isinstance(bucket, dict):
            stats["subfamily_stats"][subfamily_name] = _default_bucket()
            continue
        for k, v in _default_bucket().items():
            bucket.setdefault(k, v)
        _recompute_bucket_rates(bucket)

    # Compatibilidad: family_success = win_rate
    for family_name, bucket in stats.get("family_stats", {}).items():
        stats["family_success"][family_name] = float(bucket.get("win_rate", 0.0))

    return stats


def load_solver_stats(path: str = DEFAULT_STATS_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return default_solver_stats()

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return _ensure_stats_schema(data)
    except Exception:
        return default_solver_stats()


def save_solver_stats(stats: Dict[str, Any], path: str = DEFAULT_STATS_PATH) -> None:
    stats = _ensure_stats_schema(stats)
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)


def _ensure_solver_entry(stats: Dict[str, Any], solver_name: str) -> Dict[str, Any]:
    solver_success = stats.setdefault("solver_success", {})
    if solver_name not in solver_success:
        solver_success[solver_name] = _default_bucket()
    return solver_success[solver_name]


def _ensure_family_entry(stats: Dict[str, Any], family_name: str) -> Dict[str, Any]:
    family_stats = stats.setdefault("family_stats", {})
    if family_name not in family_stats:
        family_stats[family_name] = _default_bucket()
    return family_stats[family_name]


def _ensure_subfamily_entry(stats: Dict[str, Any], subfamily_name: str) -> Dict[str, Any]:
    subfamily_stats = stats.setdefault("subfamily_stats", {})
    if subfamily_name not in subfamily_stats:
        subfamily_stats[subfamily_name] = _default_bucket()
    return subfamily_stats[subfamily_name]


def _register_bucket_attempt(
    bucket: Dict[str, Any],
    runtime_ms: float = 0.0,
    train_valid: bool = False,
    won: bool = False,
) -> None:
    bucket["tested"] += 1
    bucket["runtime_ms_sum"] += float(runtime_ms)

    if train_valid:
        bucket["valid_on_train"] += 1

    if won:
        bucket["won"] += 1

    _recompute_bucket_rates(bucket)


def register_solver_attempt(
    stats: Dict[str, Any],
    solver_name: str,
    runtime_ms: float = 0.0,
    train_valid: bool = False,
    won: bool = False,
) -> Dict[str, Any]:
    """
    Registra intento para solver y propaga a familias/subfamilias.
    """
    stats = _ensure_stats_schema(stats)

    meta = get_solver_meta(solver_name)
    families = meta.get("families", [])
    subfamilies = meta.get("subfamilies", [])

    # Solver bucket
    solver_entry = _ensure_solver_entry(stats, solver_name)
    _register_bucket_attempt(
        solver_entry,
        runtime_ms=runtime_ms,
        train_valid=train_valid,
        won=won,
    )

    # Exponer compatibility aggregates
    stats["solver_attempts"][solver_name] = int(solver_entry.get("tested", 0))
    stats["solver_type"][solver_name] = meta.get("mode", "static")
    stats["solver_kind"][solver_name] = meta.get("kind", "unknown")

    # Family buckets
    for family in families:
        family_entry = _ensure_family_entry(stats, family)
        _register_bucket_attempt(
            family_entry,
            runtime_ms=runtime_ms,
            train_valid=train_valid,
            won=won,
        )
        stats["family_success"][family] = float(family_entry.get("win_rate", 0.0))

    # Subfamily buckets
    for subfamily in subfamilies:
        subfamily_entry = _ensure_subfamily_entry(stats, subfamily)
        _register_bucket_attempt(
            subfamily_entry,
            runtime_ms=runtime_ms,
            train_valid=train_valid,
            won=won,
        )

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
    stats = _ensure_stats_schema(stats)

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
            won=False,  # solo el solver primario cuenta como "winner"
        )

    return stats


def register_task_outcome(
    stats: Dict[str, Any],
    solver_name: Optional[str],
    success_exact: bool = False,
    train_valid: bool = False,
    runtime_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Helper simple para runner.py:
    registra el outcome de la tarea si hubo solver seleccionado.
    """
    if not solver_name:
        return stats

    return register_solver_attempt(
        stats=stats,
        solver_name=solver_name,
        runtime_ms=runtime_ms,
        train_valid=train_valid,
        won=success_exact,
    )


def get_solver_history(stats: Dict[str, Any], solver_name: str) -> Dict[str, Any]:
    stats = _ensure_stats_schema(stats)
    return stats.get("solver_success", {}).get(solver_name, _default_bucket())


def get_family_history(stats: Dict[str, Any], family_name: str) -> Dict[str, Any]:
    stats = _ensure_stats_schema(stats)
    return stats.get("family_stats", {}).get(family_name, _default_bucket())


def get_subfamily_history(stats: Dict[str, Any], subfamily_name: str) -> Dict[str, Any]:
    stats = _ensure_stats_schema(stats)
    return stats.get("subfamily_stats", {}).get(subfamily_name, _default_bucket())


def summarize_solver_stats(stats: Dict[str, Any], top_k: int = 10) -> Dict[str, Any]:
    stats = _ensure_stats_schema(stats)

    solver_items = list(stats.get("solver_success", {}).items())
    family_items = list(stats.get("family_stats", {}).items())
    subfamily_items = list(stats.get("subfamily_stats", {}).items())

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

    top_families = sorted(
        family_items,
        key=lambda kv: (kv[1].get("win_rate", 0.0), kv[1].get("tested", 0)),
        reverse=True,
    )[:top_k]

    top_subfamilies = sorted(
        subfamily_items,
        key=lambda kv: (kv[1].get("win_rate", 0.0), kv[1].get("tested", 0)),
        reverse=True,
    )[:top_k]

    return {
        "top_win_rate": by_win_rate,
        "top_valid_rate": by_valid_rate,
        "top_usage": by_usage,
        "top_families": top_families,
        "top_subfamilies": top_subfamilies,
        "family_success": stats.get("family_success", {}),
        "solver_attempts": stats.get("solver_attempts", {}),
        "meta": stats.get("meta", {}),
    }


def compact_solver_stats_for_routing(stats: Dict[str, Any]) -> Dict[str, Any]:
    """
    Devuelve una vista compacta para family_router / solver_priority / scheduler.
    """
    stats = _ensure_stats_schema(stats)

    return {
        "solver_success": stats.get("solver_success", {}),
        "solver_attempts": stats.get("solver_attempts", {}),
        "family_success": stats.get("family_success", {}),
        "family_stats": stats.get("family_stats", {}),
        "subfamily_stats": stats.get("subfamily_stats", {}),
        "solver_type": stats.get("solver_type", {}),
        "solver_kind": stats.get("solver_kind", {}),
        "meta": stats.get("meta", {}),
    }