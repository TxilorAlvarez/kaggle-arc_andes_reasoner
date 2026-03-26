from typing import List, Callable
from src.io import Grid
from src.grid_ops import grid_to_list
from src.solvers.color_rules import solve_by_color_mapping

def grids_equal(g1: Grid, g2: Grid) -> bool:
    return grid_to_list(g1) == grid_to_list(g2)

def solve_task(task: dict, solvers: List[Callable]) -> List[List[List[int]]]:
    """Prueba heurísticas dinámicas y estáticas para encontrar la regla."""
    
    # --- 1. INTENTO DINÁMICO (Inducción de Reglas) ---
    # Si el motor de colores encuentra una regla lógica, la usamos directamente.
    color_preds = solve_by_color_mapping(task)
    if color_preds is not None:
        return color_preds

    # --- 2. INTENTO ESTÁTICO (Primitivas rígidas) ---
    best_solver = None
    for solver in solvers:
        works = True
        for ex in task['train']:
            try:
                pred = solver(ex['input'])
                if not grids_equal(pred, ex['output']):
                    works = False
                    break
            except Exception:
                works = False
                break
        
        if works:
            best_solver = solver
            break
            
    # Aplicar la regla rígida descubierta al TEST
    predictions = []
    for test_input in task['test']:
        try:
            if best_solver:
                pred = grid_to_list(best_solver(test_input))
            else:
                pred = grid_to_list(test_input)  # Fallback
        except:
            pred = grid_to_list(test_input)
            
        predictions.append(pred)
        
    return predictions