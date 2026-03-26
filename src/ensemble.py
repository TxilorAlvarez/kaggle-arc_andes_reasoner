from typing import List, Callable, Dict
from src.io import Grid
from src.grid_ops import grid_to_list
from src.solvers.color_rules import solve_by_color_mapping
import signal

# ============== PROTECCIONES ==============

MAX_GRID_SIZE = 900  # 30x30 = 900 celdas. ARC nunca pasa de esto.

def _grid_too_large(g) -> bool:
    """Verifica si un grid excede el tamaño máximo de ARC."""
    try:
        raw = g.grid if hasattr(g, 'grid') else g
        if not raw or not raw[0]:
            return True
        rows = len(raw)
        cols = len(raw[0])
        return rows * cols > MAX_GRID_SIZE or rows > 30 or cols > 30
    except Exception:
        return True

def _safe_call(func, x):
    """Llama una función con protección de tamaño."""
    try:
        result = func(x)
        if result is None:
            return None
        if _grid_too_large(result):
            return None
        return result
    except Exception:
        return None

def grids_equal(g1: Grid, g2: Grid) -> bool:
    return grid_to_list(g1) == grid_to_list(g2)

def solve_task(task: dict, solvers: List[Callable]) -> List[Dict[str, List[List[int]]]]:
    """Orquestador con Síntesis de Programas (Profundidad 1 y 2)."""
    
    valid_solvers = []
    
    # --- 1. GENERAR HIPÓTESIS ---
    all_hypotheses = []
    
    # Profundidad 1
    for s in solvers:
        all_hypotheses.append((s.__name__, s))
        
    # Profundidad 2 (composición f(g(x)))
    for s1 in solvers:
        for s2 in solvers:
            if s1 == s2:
                continue
            name = f"{s2.__name__}_THEN_{s1.__name__}"
            composed_func = lambda x, f=s2, g=s1: _safe_compose(f, g, x)
            all_hypotheses.append((name, composed_func))

    # --- 2. PROBAR HIPÓTESIS EN TRAIN ---
    for name, solver in all_hypotheses:
        works = True
        for ex in task['train']:
            try:
                pred = _safe_call(solver, ex['input'])
                if pred is None:
                    works = False
                    break
                if not grids_equal(pred, ex['output']):
                    works = False
                    break
            except Exception:
                works = False
                break
                
        if works:
            valid_solvers.append(solver)

    # --- 3. MOTOR DE COLORES DINÁMICO ---
    color_preds = solve_by_color_mapping(task)
    
    # --- 4. ASIGNAR RESULTADOS AL TEST ---
    predictions = []
    for i, test_input in enumerate(task['test']):
        pred1 = None
        pred2 = None
        
        # Intento 1 (Color > Estáticos)
        if color_preds is not None:
            pred1 = color_preds[i]
        elif len(valid_solvers) > 0:
            try:
                r = _safe_call(valid_solvers[0], test_input)
                if r is not None:
                    pred1 = grid_to_list(r)
            except:
                pass
            
        # Intento 2
        if len(valid_solvers) > 1 and color_preds is None:
            try:
                r = _safe_call(valid_solvers[1], test_input)
                if r is not None:
                    pred2 = grid_to_list(r)
            except:
                pass
        elif color_preds is not None and len(valid_solvers) > 0:
            try:
                r = _safe_call(valid_solvers[0], test_input)
                if r is not None:
                    pred2 = grid_to_list(r)
            except:
                pass
            
        # Fallbacks
        if pred1 is None: 
            pred1 = grid_to_list(test_input)
        if pred2 is None:
            train_out_shape = grid_to_list(task['train'][0]['output'])
            pred2 = [[0]*len(train_out_shape[0]) for _ in range(len(train_out_shape))]
            
        predictions.append({"attempt_1": pred1, "attempt_2": pred2})
        
    return predictions


def _safe_compose(f, g, x):
    """Composición con protección de tamaño intermedia."""
    intermediate = f(x)
    if intermediate is None:
        return None
    if _grid_too_large(intermediate):
        return None
    return g(intermediate)
