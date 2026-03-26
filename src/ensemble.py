from typing import List, Callable
from src.io import Grid
from src.grid_ops import grid_to_list

def grids_equal(g1: Grid, g2: Grid) -> bool:
    return grid_to_list(g1) == grid_to_list(g2)

def solve_task(task: dict, solvers: List[Callable]) -> List[List[List[int]]]:
    """Encuentra el solver que resuelve perfectamente el 'train', y lo aplica al 'test'."""
    best_solver = None
    
    # 1. Buscar la regla latente en TRAIN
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
            break  # ¡Encontramos la regla!
            
    # 2. Aplicar la regla descubierta al TEST
    predictions = []
    for test_input in task['test']:
        try:
            if best_solver:
                pred = grid_to_list(best_solver(test_input))
            else:
                pred = grid_to_list(test_input)  # Fallback a Identity
        except:
            pred = grid_to_list(test_input)
            
        predictions.append(pred)
        
    return predictions