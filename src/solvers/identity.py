import numpy as np

def extract_panels(grid):
    """Encuentra líneas separadoras completas y extrae los sub-paneles."""
    grid = np.array(grid)
    h, w = grid.shape
    
    # Buscar filas y columnas que sean de un solo color (líneas separadoras)
    row_is_uniform = [len(set(grid[r, :])) == 1 for r in range(h)]
    col_is_uniform = [len(set(grid[:, c])) == 1 for c in range(w)]
    
    # Si no hay líneas separadoras o todo es separador, no es este tipo de task
    if sum(row_is_uniform) == 0 and sum(col_is_uniform) == 0:
        return None
    if sum(row_is_uniform) == h or sum(col_is_uniform) == w:
        return None

    # Extraer los paneles saltando los separadores
    # (Lógica simplificada: partimos la grilla por los índices uniformes)
    row_splits = [-1] + [i for i, val in enumerate(row_is_uniform) if val] + [h]
    col_splits = [-1] + [i for i, val in enumerate(col_is_uniform) if val] + [w]
    
    panels = []
    for i in range(len(row_splits)-1):
        for j in range(len(col_splits)-1):
            r_start, r_end = row_splits[i]+1, row_splits[i+1]
            c_start, c_end = col_splits[j]+1, col_splits[j+1]
            
            if r_end > r_start and c_end > c_start:
                panels.append(grid[r_start:r_end, c_start:c_end])
                
    return panels

def solve_grid_overlay_dynamic(task: dict):
    """
    Solver Dinámico: Extrae paneles de la grilla y los superpone (Overlay).
    Ignora el color 0 (fondo) al superponer.
    """
    # 1. Validar contra el train set
    for ex in task.get("train", []):
        x = np.array(ex["input"])
        y_true = np.array(ex["output"])
        
        panels = extract_panels(x)
        if not panels or len(panels) < 2:
            return None # No se encontraron paneles válidos
            
        # Verificar que todos los paneles tengan el mismo tamaño
        shape = panels[0].shape
        if any(p.shape != shape for p in panels):
            return None
            
        # Superponer (Overlay): si el píxel no es 0, lo ponemos
        overlay = np.zeros(shape, dtype=int)
        for p in panels:
            mask = p != 0
            overlay[mask] = p[mask]
            
        # Si la superposición no coincide con el output de train, este solver no sirve para esta task
        if overlay.shape != y_true.shape or not np.array_equal(overlay, y_true):
            return None

    # 2. Si pasó TODOS los ejemplos de train, resolvemos el test
    predictions = []
    for ex in task.get("test", []):
        x = np.array(ex["input"])
        panels = extract_panels(x)
        
        if not panels:
            return None
            
        shape = panels[0].shape
        overlay = np.zeros(shape, dtype=int)
        for p in panels:
            mask = p != 0
            overlay[mask] = p[mask]
            
        predictions.append(overlay.tolist())
        
    return predictions