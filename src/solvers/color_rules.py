from typing import List, Optional
from src.io import Grid
from src.grid_ops import grid_to_list, grid_size

def infer_color_mapping(train_examples: List[dict]) -> Optional[dict]:
    """Deduce si hay un mapeo de colores exacto entre input y output en el train."""
    mapping = {}
    
    for ex in train_examples:
        inp = grid_to_list(ex['input'])
        out = grid_to_list(ex['output'])
        
        # Si cambian las dimensiones, esta regla no sirve para esta tarea
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None 
            
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                in_color = inp[r][c]
                out_color = out[r][c]
                
                if in_color not in mapping:
                    mapping[in_color] = out_color
                elif mapping[in_color] != out_color:
                    # Contradicción: un color se mapea a dos distintos. No es una regla de color pura.
                    return None 
                    
    return mapping

def apply_color_mapping(grid: Grid, mapping: dict) -> Grid:
    """Aplica el diccionario de colores aprendido a una nueva grilla."""
    g = grid_to_list(grid)
    out = []
    for row in g:
        out_row = [mapping.get(val, val) for val in row]
        out.append(out_row)
    return Grid(grid=out)

def solve_by_color_mapping(task: dict) -> Optional[List[List[List[int]]]]:
    """Solver a nivel de tarea: Aprende del train y resuelve el test."""
    mapping = infer_color_mapping(task['train'])
    
    if mapping is None:
        return None  # No pudo encontrar una regla lógica
        
    # ¡Encontramos la regla de colores! Aplicarla al test
    predictions = []
    for test_input in task['test']:
        pred_grid = apply_color_mapping(test_input, mapping)
        predictions.append(grid_to_list(pred_grid))
        
    return predictions