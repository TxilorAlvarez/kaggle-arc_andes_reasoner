import numpy as np

def get_repeating_tile(grid):
    """Encuentra el azulejo (tile) más pequeño que, al repetirse, forma la cuadrícula completa."""
    grid = np.array(grid)
    h, w = grid.shape
    
    # Probar todos los tamaños posibles de sub-cuadrículas
    for th in range(1, h + 1):
        if h % th != 0: continue
            
        for tw in range(1, w + 1):
            if w % tw != 0: continue
            if th == h and tw == w: continue # Ignorar si es el tamaño original (no comprime)
            
            tile = grid[:th, :tw]
            # Reconstruir la grilla grande repitiendo el tile
            reconstructed = np.tile(tile, (h // th, w // tw))
            
            if np.array_equal(grid, reconstructed):
                return tile.tolist()
    return None

def solve_repeating_tile_compression(task: dict):
    """
    Solver Dinámico: (Compresión)
    Input = Patrón grande repetido. Output = El azulejo base.
    """
    for ex in task.get("train", []):
        x = ex["input"]
        y = ex["output"]
        
        tile = get_repeating_tile(x)
        # Si no encontramos patrón, o el patrón no es exactamente igual a la salida de train -> falla
        if tile is None or tile != y:
            return None
            
    # Si pasó todos los ejemplos de train, resolvemos test
    preds = []
    for ex in task.get("test", []):
        tile = get_repeating_tile(ex["input"])
        if tile is None: 
            return None
        preds.append(tile)
        
    return preds

def solve_repeating_tile_expansion(task: dict):
    """
    Solver Dinámico: (Expansión)
    Input = Azulejo pequeño. Output = Cuadrícula grande repitiéndolo.
    """
    h_ratio, w_ratio = None, None
    
    for ex in task.get("train", []):
        x = np.array(ex["input"])
        y = np.array(ex["output"])
        
        if len(x.shape) != 2 or len(y.shape) != 2: return None
        
        # La salida debe ser un múltiplo de la entrada
        if y.shape[0] % x.shape[0] != 0 or y.shape[1] % x.shape[1] != 0: 
            return None
            
        hr = y.shape[0] // x.shape[0]
        wr = y.shape[1] // x.shape[1]
        
        # El ratio de expansión debe ser constante en todos los ejemplos
        if h_ratio is None:
            h_ratio, w_ratio = hr, wr
        elif h_ratio != hr or w_ratio != wr:
            return None
            
        reconstructed = np.tile(x, (hr, wr))
        if not np.array_equal(y, reconstructed):
            return None
            
    if h_ratio is None: return None
    
    # Resolver test
    preds = []
    for ex in task.get("test", []):
        x = np.array(ex["input"])
        out = np.tile(x, (h_ratio, w_ratio)).tolist()
        preds.append(out)
        
    return preds