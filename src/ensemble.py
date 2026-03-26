from typing import List, Callable, Dict
from src.io import Grid
from src.grid_ops import grid_to_list
from src.solvers.color_rules import solve_by_color_mapping

def grids_equal(g1: Grid, g2: Grid) -> bool:
    return grid_to_list(g1) == grid_to_list(g2)

def solve_task(task: dict, solvers: List[Callable]) -> List[Dict[str, List[List[int]]]]:
    """Orquestador con Síntesis de Programas (Profundidad 1 y 2)."""
    
    valid_solvers = []
    
    # --- 1. GENERAR EL ESPACIO DE HIPÓTESIS (Program Synthesis) ---
    all_hypotheses = []
    
    # Profundidad 1 (Primitivas individuales)
    for s in solvers:
        all_hypotheses.append((s.__name__, s))
        
    # Profundidad 2 (Composición de 2 funciones: f(g(x)))
    for s1 in solvers:
        for s2 in solvers:
            if s1 == s2: continue # Evitar hacer espejo(espejo(x)) que anula el efecto
            name = f"{s2.__name__}_THEN_{s1.__name__}"
            # TRUCO DE PYTHON: Usamos argumentos por defecto (f=s2, g=s1) 
            # para evitar que el bucle for sobreescriba la referencia de la función.
            composed_func = lambda x, f=s2, g=s1: f(g(x))
            all_hypotheses.append((name, composed_func))

    # --- 2. PROBAR TODAS LAS 132 HIPÓTESIS EN EL TRAIN ---
    for name, solver in all_hypotheses:
        works = True
        for ex in task['train']:
            try:
                pred = solver(ex['input'])
                if not grids_equal(pred, ex['output']):
                    works = False
                    break
            except Exception:
                # Si una combinación es inválida (ej. rotar un output vacío), la descartamos
                works = False
                break
                
        if works:
            valid_solvers.append(solver)
            # print(f"¡Regla descubierta!: {name}") # Descomentar para ver cómo piensa la IA

    # --- 3. PROBAR EL MOTOR DE COLORES DINÁMICO ---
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
            try: pred1 = grid_to_list(valid_solvers[0](test_input))
            except: pass
            
        # Intento 2
        if len(valid_solvers) > 1 and color_preds is None:
            try: pred2 = grid_to_list(valid_solvers[1](test_input))
            except: pass
        elif color_preds is not None and len(valid_solvers) > 0:
            try: pred2 = grid_to_list(valid_solvers[0](test_input))
            except: pass
            
        # Fallbacks (Modo Supervivencia)
        if pred1 is None: 
            pred1 = grid_to_list(test_input)
        if pred2 is None:
            train_out_shape = grid_to_list(task['train'][0]['output'])
            pred2 = [[0]*len(train_out_shape[0]) for _ in range(len(train_out_shape))]
            
        predictions.append({"attempt_1": pred1, "attempt_2": pred2})
        
    return predictions