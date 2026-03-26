from typing import List, Callable, Dict
from src.io import Grid
from src.grid_ops import grid_to_list
from src.solvers.color_rules import solve_by_color_mapping
from src.solvers.llm_generated import solve_recolor_by_indicator

def grids_equal(g1: Grid, g2: Grid) -> bool:
    return grid_to_list(g1) == grid_to_list(g2)

def solve_task(task: dict, solvers: List[Callable]) -> List[Dict[str, List[List[int]]]]:
    """Orquestador con Síntesis de Programas (Profundidad 1 y 2) + LLM Solvers."""
    
    valid_solvers = []
    
    # --- 1. GENERAR HIPÓTESIS ---
    all_hypotheses = []
    
    # Profundidad 1
    for s in solvers:
        all_hypotheses.append((s.__name__, s))
        
    # Profundidad 2 (Composición)
    for s1 in solvers:
        for s2 in solvers:
            if s1 == s2: continue
            name = f"{s2.__name__}_THEN_{s1.__name__}"
            composed_func = lambda x, f=s2, g=s1: f(g(x))
            all_hypotheses.append((name, composed_func))

    # --- 2. PROBAR HIPÓTESIS EN TRAIN ---
    for name, solver in all_hypotheses:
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

    # --- 3. SOLVERS DINÁMICOS (TASK-LEVEL) ---
    color_preds = solve_by_color_mapping(task)
    
    # Probar el solver de recoloreo por indicador
    indicator_preds = None
    try:
        test_preds = solve_recolor_by_indicator(task)
        # Verificar contra train
        works = True
        for ex in task['train']:
            temp_task = {'train': task['train'], 'test': [ex['input']]}
            temp_pred = solve_recolor_by_indicator(temp_task)
            if temp_pred and temp_pred[0] != grid_to_list(ex['output']):
                works = False
                break
        if works:
            indicator_preds = test_preds
    except Exception:
        pass
    
    # --- 4. ASIGNAR PREDICCIONES ---
    predictions = []
    for i, test_input in enumerate(task['test']):
        pred1 = None
        pred2 = None
        
        # Prioridad: Indicador > Color > Estáticos
        if indicator_preds is not None:
            pred1 = indicator_preds[i]
        elif color_preds is not None:
            pred1 = color_preds[i]
        elif len(valid_solvers) > 0:
            try: pred1 = grid_to_list(valid_solvers[0](test_input))
            except: pass
            
        # Attempt 2
        if len(valid_solvers) > 1 and pred1 is None:
            try: pred2 = grid_to_list(valid_solvers[1](test_input))
            except: pass
        elif color_preds is not None and len(valid_solvers) > 0:
            try: pred2 = grid_to_list(valid_solvers[0](test_input))
            except: pass
        elif indicator_preds is not None and color_preds is not None:
            pred2 = color_preds[i]
            
        # Fallbacks
        if pred1 is None: 
            pred1 = grid_to_list(test_input)
        if pred2 is None:
            train_out = grid_to_list(task['train'][0]['output'])
            pred2 = [[0]*len(train_out[0]) for _ in range(len(train_out))]
            
        predictions.append({"attempt_1": pred1, "attempt_2": pred2})
        
    return predictions