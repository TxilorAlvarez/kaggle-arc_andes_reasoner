"""
src/solvers/llm_generated/__init__.py
Exporta funciones del archivo plano llm_generated.py
"""

import os
import sys
import importlib.util
from typing import Callable, Dict, Any

# ── Importar funciones del archivo plano (una carpeta arriba) ──────────
import importlib.util as _ilu
_flat = os.path.join(os.path.dirname(__file__), '..', 'llm_generated.py')
_flat = os.path.normpath(_flat)

if os.path.exists(_flat):
    _spec = _ilu.spec_from_file_location("llm_generated_flat", _flat)
    _mod  = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    
    # Exportar todas las funciones públicas
    solve_alternating_tile   = getattr(_mod, 'solve_alternating_tile',   None)
    solve_self_tiling        = getattr(_mod, 'solve_self_tiling',        None)
    solve_recolor_by_indicator = getattr(_mod, 'solve_recolor_by_indicator', None)
else:
    solve_alternating_tile     = None
    solve_self_tiling          = None
    solve_recolor_by_indicator = None

# ── Auto-loader para archivos en este directorio ───────────────────────
SOLVERS: Dict[str, Callable] = {}

def _load_solver(file_path: str):
    try:
        name = "llm_" + os.path.basename(file_path).replace(".py", "")
        spec = _ilu.spec_from_file_location(name, file_path)
        if spec is None or spec.loader is None:
            return None
        module = _ilu.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, "solve_task", None)
    except Exception:
        return None

_DIR = os.path.dirname(__file__)
for _f in os.listdir(_DIR):
    if _f.endswith(".py") and _f != "__init__.py":
        _fn = _load_solver(os.path.join(_DIR, _f))
        if callable(_fn):
            SOLVERS[_f[:-3]] = _fn

def solve_llm_generated_static(task: dict) -> Any:
    for tid, fn in SOLVERS.items():
        try:
            r = fn(task)
            if r is not None:
                return r
        except Exception:
            continue
    return None
