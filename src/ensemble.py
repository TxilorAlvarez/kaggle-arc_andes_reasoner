from typing import List, Callable, Dict, Any
from src.io import Grid
from src.grid_ops import grid_to_list
from src.solvers.color_rules import solve_by_color_mapping

def grids_equal(g1: Grid, g2: Grid) -> bool:
    return grid_to_list(g1) == grid_to_list(g2)

def solve_task(task: dict, solvers: List[Callable]) -> List[Dict[str, List[List[int]]]]:
    """El Orquestador: Retorna attempt_1 y attempt_2 inteligentemente."""
    
    # 1. Buscar solvers que pasen el 100% del TRAIN
    valid_solvers = []
    
    # Probamos primitivas estáticas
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
            valid_solvers.append(solver)

    # Probamos el motor dinámico de color
    color_preds = solve_by_color_mapping(task)
    
    # 2. Generar predicciones para el TEST
    predictions = []
    for i, test_input in enumerate(task['test']):
        pred1 = None
        pred2 = None
        
        # Asignar Attempt 1 (Prioridad: Motor de Color Dinámico > Primer Solver Estático)
        if color_preds is not None:
            pred1 = color_preds[i]
        elif len(valid_solvers) > 0:
            pred1 = grid_to_list(valid_solvers[0](test_input))
        else:
            pred1 = grid_to_list(test_input) # Fallback 1: Copiar Input
            
        # Asignar Attempt 2 (Prioridad: Segundo Solver Estático > Grilla Vacía del tamaño del output del train)
        if len(valid_solvers) > 1:
            # Si hay una segunda hipótesis válida, ¡úsala!
            pred2 = grid_to_list(valid_solvers[1](test_input))
        elif color_preds is not None and len(valid_solvers) > 0:
            # Si usamos color en intento 1, usamos el solver estático en intento 2
            pred2 = grid_to_list(valid_solvers[0](test_input))
        else:
            # Fallback 2 astuto: A menudo la respuesta tiene el mismo tamaño que el output del train.
            # Creamos una grilla negra con el tamaño del primer output del train.
            train_out_shape = grid_to_list(task['train'][0]['output'])
            pred2 = [[0]*len(train_out_shape[0]) for _ in range(len(train_out_shape))]
            
        predictions.append({
            "attempt_1": pred1,
            "attempt_2": pred2
        })
        
    return predictions