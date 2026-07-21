from typing import Dict, Any, Optional
from src.induction_engine import _apply_program


def _to_raw(g):
    """Convierte Grid object o cualquier formato a lista plana de listas."""
    if g is None:
        return [[0]]
    if hasattr(g, "grid"):
        g = g.grid
    if hasattr(g, "tolist"):
        g = g.tolist()
    if isinstance(g, (list, tuple)):
        try:
            return [[int(c) for c in row] for row in g]
        except Exception:
            return [[0]]
    return [[0]]


def get_neighbors(grid, r, c):
    """Extrae los 4 vecinos ortogonales (Top, Bottom, Left, Right). 'B' significa Borde."""
    t = grid[r-1][c] if r > 0 else "B"
    b = grid[r+1][c] if r < len(grid)-1 else "B"
    l = grid[r][c-1] if c > 0 else "B"
    ri = grid[r][c+1] if c < len(grid[0])-1 else "B"
    return (t, b, l, ri)

def attempt_pixel_correction(task: Dict[str, Any], induction_meta: Dict[str, Any]) -> Optional[list]:
    ops = induction_meta.get("ops")
    if not ops: return None
    op_fns =[fn for name, fn in ops]
    
    # 0. Pre-calcular las predicciones de train para no repetir el costoso _apply_program
    train_data = []
    for pair in task.get("train",[]):
        inp = _to_raw(pair["input"])
        out = _to_raw(pair["output"])
        pred = _apply_program(op_fns, tuple(tuple(r) for r in inp))
        if pred is None: return None
        # Si las dimensiones no coinciden, este corrector pixel-a-pixel no aplica
        if len(pred) != len(out) or len(pred[0]) != len(out[0]): return None
        train_data.append((inp, out, pred))
        
    # Funciones extractoras de contexto
    def ctx_global(inp, pred, r, c, h_in, w_in):
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        return (i_val, pred[r][c])
        
    def ctx_spatial(inp, pred, r, c, h_in, w_in):
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        return (i_val, pred[r][c], r % h_in if h_in > 0 else 0, c % w_in if w_in > 0 else 0)
        
    def ctx_neighbors(inp, pred, r, c, h_in, w_in):
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        return (i_val, pred[r][c], get_neighbors(pred, r, c))

    def ctx_positional(inp, pred, r, c, h_in, w_in):
        """Posicion absoluta + valor predicho — captura reglas diagonales y bordes."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        on_diag_main = (r == c)
        on_diag_anti = (r + c == max(len(pred)-1, len(pred[0])-1) if pred else False)
        on_border = (r == 0 or c == 0 or
                     r == len(pred)-1 or
                     (pred and c == len(pred[0])-1))
        return (i_val, pred[r][c], on_diag_main, on_diag_anti, on_border)

    def ctx_row_col(inp, pred, r, c, h_in, w_in):
        """Fila y columna absolutas — captura reglas de bandas."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        return (i_val, pred[r][c], r, c)

    # ── NUEVAS ESTRATEGIAS v2 ──────────────────────────────

    def ctx_input_neighborhood(inp, pred, r, c, h_in, w_in):
        """Contexto basado en vecinos del INPUT (no del pred).
        Captura: el color original y su contexto local determinan la corrección."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        i_neighbors = get_neighbors(inp, r, c) if r < h_in and c < w_in else ("B","B","B","B")
        return (i_val, pred[r][c], i_neighbors)

    def ctx_relative_pos(inp, pred, r, c, h_in, w_in):
        """Posición relativa normalizada (cuadrante + borde).
        Captura: reglas que dependen de 'arriba/abajo/izquierda/derecha'."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        h_pred = len(pred)
        w_pred = len(pred[0]) if pred else 1
        quad_r = 0 if r < h_pred // 2 else 1
        quad_c = 0 if c < w_pred // 2 else 1
        on_border = (r == 0 or c == 0 or r == h_pred - 1 or c == w_pred - 1)
        return (i_val, pred[r][c], quad_r, quad_c, on_border)

    def ctx_color_count(inp, pred, r, c, h_in, w_in):
        """Contexto basado en cuántos vecinos tienen el mismo color.
        Captura: píxeles aislados vs píxeles en grupo."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        p_val = pred[r][c]
        same_count = 0
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < len(pred) and 0 <= nc < len(pred[0]):
                if pred[nr][nc] == p_val:
                    same_count += 1
        return (i_val, p_val, same_count)

    def ctx_input_pred_diff(inp, pred, r, c, h_in, w_in):
        """Si el input y pred difieren, más contexto local del input.
        Captura: reglas que solo aplican donde hubo un cambio."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        p_val = pred[r][c]
        changed = (i_val != p_val) if isinstance(i_val, int) else True
        i_neighbors = get_neighbors(inp, r, c) if r < h_in and c < w_in else ("B","B","B","B")
        # Contar colores únicos en vecindad del input
        n_colors = len(set(v for v in i_neighbors if v != "B"))
        return (i_val, p_val, changed, n_colors)

    def ctx_obj_region(inp, pred, r, c, h_in, w_in):
        """Contexto basado en si el pixel pertenece a una región conectada.
        Captura: operaciones que afectan objetos enteros."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        p_val = pred[r][c]
        # Aproximación rápida: contar el tamaño del bloque del mismo color
        # usando solo vecinos inmediatos (8-conectividad)
        same_8 = 0
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < len(pred) and 0 <= nc < len(pred[0]):
                    if pred[nr][nc] == p_val:
                        same_8 += 1
        return (i_val, p_val, same_8)

    def ctx_dual_neighbors(inp, pred, r, c, h_in, w_in):
        """Combina vecinos de input Y pred. Máxima información contextual."""
        i_val = inp[r][c] if r < h_in and c < w_in else "OUT"
        p_val = pred[r][c]
        p_neighbors = get_neighbors(pred, r, c)
        i_neighbors = get_neighbors(inp, r, c) if r < h_in and c < w_in else ("B","B","B","B")
        return (i_val, p_val, i_neighbors, p_neighbors)

    strategies =[
        # Estrategias originales
        ("Color Global",        ctx_global),
        ("Módulo Espacial",     ctx_spatial),
        ("Posicional Abs",      ctx_positional),
        ("Fila-Columna",        ctx_row_col),
        ("Vecindad Local",      ctx_neighbors),
        # Nuevas estrategias v2
        ("Input Neighborhood",  ctx_input_neighborhood),
        ("Relative Position",   ctx_relative_pos),
        ("Color Count",         ctx_color_count),
        ("Input-Pred Diff",     ctx_input_pred_diff),
        ("Object Region",       ctx_obj_region),
        ("Dual Neighbors",      ctx_dual_neighbors),
    ]
    
    for strat_name, ctx_fn in strategies:
        patch_map = {}
        for inp, out, pred in train_data:
            h_in, w_in = len(inp), len(inp[0])
            for r in range(len(out)):
                for c in range(len(out[0])):
                    ctx = ctx_fn(inp, pred, r, c, h_in, w_in)
                    t_val = out[r][c]
                    if ctx not in patch_map:
                        patch_map[ctx] = t_val
                    elif patch_map[ctx] != t_val:
                        patch_map[ctx] = "CONTRADICTION"
                        
        # Filtrar reglas válidas (que cambien el color predicho y no tengan contradicción)
        # Nota: ctx[1] siempre contiene el pred[r][c] en nuestras 3 funciones
        safe_patch_map = {k: v for k, v in patch_map.items() if v != "CONTRADICTION" and v != k[1]}
        
        if not safe_patch_map:
            continue
            
        # Validar si este parche logra el 1.0 exacto en todos los ejemplos
        success = True
        for inp, out, pred in train_data:
            h_in, w_in = len(inp), len(inp[0])
            patched_pred =[list(row) for row in pred]
            for r in range(len(out)):
                for c in range(len(out[0])):
                    ctx = ctx_fn(inp, pred, r, c, h_in, w_in)
                    if ctx in safe_patch_map:
                        patched_pred[r][c] = safe_patch_map[ctx]
            if patched_pred != out:
                success = False
                break
                
        if success:
            # print(f"🌟 PARCHE ENCONTRADO usando {strat_name} ({len(safe_patch_map)} reglas)")
            
            # Aplicar a Test
            test_preds = []
            for pair in task.get("test",[]):
                inp = _to_raw(pair["input"])
                pred = _apply_program(op_fns, tuple(tuple(r) for r in inp))
                if pred is None: return None
                patched_pred =[list(row) for row in pred]
                h_in, w_in = len(inp), len(inp[0])
                for r in range(len(patched_pred)):
                    for c in range(len(patched_pred[0])):
                        ctx = ctx_fn(inp, pred, r, c, h_in, w_in)
                        if ctx in safe_patch_map:
                            patched_pred[r][c] = safe_patch_map[ctx]
                test_preds.append({"attempt_1": patched_pred, "attempt_2": [list(row) for row in pred]})
            return test_preds
            
    # print("  [!] Ninguna estrategia contextual logró el 1.0 exacto.")
    return None
