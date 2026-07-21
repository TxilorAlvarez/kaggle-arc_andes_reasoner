"""
structured_color_remap.py — Solver de remapeo estructural de colores
ANDES REASONER — ARC-AGI-2

El runner llama: result = solver_fn(task)
donde task = {'train': [{'input':..,'output':..},...], 'test': [{'input':..},...]}
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

Grid = List[List[int]]


def _grid_shape(grid: Grid) -> Tuple[int, int]:
    return len(grid), (len(grid[0]) if grid else 0)


def _apply_mapping(grid: Grid, mapping: Dict[int, int]) -> Grid:
    return [[mapping.get(cell, cell) for cell in row] for row in grid]


def _get_border_colors(grid: Grid) -> set:
    h, w = _grid_shape(grid)
    if h == 0 or w == 0:
        return set()
    border = set()
    for c in range(w):
        border.add(grid[0][c])
        border.add(grid[h-1][c])
    for r in range(h):
        border.add(grid[r][0])
        border.add(grid[r][w-1])
    return border


# ─────────────────────────────────────────────────────────────
# ESTRATEGIA 1: Permutación global consistente
# ─────────────────────────────────────────────────────────────

def _try_global_permutation(train: List[Dict]) -> Optional[Dict[int, int]]:
    """Aprende mapping color→color consistente en todos los train pairs."""
    mapping = {}
    for pair in train:
        inp = pair['input']
        out = pair.get('output')
        if out is None:
            return None
        ih, iw = _grid_shape(inp)
        oh, ow = _grid_shape(out)
        if ih != oh or iw != ow:
            return None
        for r in range(ih):
            for c in range(iw):
                ci, co = inp[r][c], out[r][c]
                if ci in mapping:
                    if mapping[ci] != co:
                        return None
                else:
                    mapping[ci] = co
    if not mapping:
        return None
    if all(k == v for k, v in mapping.items()):
        return None
    return mapping


# ─────────────────────────────────────────────────────────────
# ESTRATEGIA 2: Swap de exactamente 2 colores
# ─────────────────────────────────────────────────────────────

def _try_color_swap(train: List[Dict]) -> Optional[Tuple[int, int]]:
    mapping = _try_global_permutation(train)
    if mapping is None:
        return None
    changes = [(k, v) for k, v in mapping.items() if k != v]
    if len(changes) != 2:
        return None
    (c1_in, c1_out), (c2_in, c2_out) = changes
    if c1_in == c2_out and c2_in == c1_out:
        return (c1_in, c2_in)
    return None


# ─────────────────────────────────────────────────────────────
# ESTRATEGIA 3: Recolor de 1-3 colores
# ─────────────────────────────────────────────────────────────

def _try_recolor_few(train: List[Dict], max_changes: int = 3) -> Optional[Dict[int, int]]:
    mapping = _try_global_permutation(train)
    if mapping is None:
        return None
    changes = sum(1 for k, v in mapping.items() if k != v)
    if changes <= max_changes:
        return mapping
    return None


# ─────────────────────────────────────────────────────────────
# ESTRATEGIA 4: Mapeo por rol borde/interior
# ─────────────────────────────────────────────────────────────

def _try_role_based_mapping(train: List[Dict]) -> Optional[Dict]:
    border_map   = {}
    interior_map = {}
    for pair in train:
        inp = pair['input']
        out = pair.get('output')
        if out is None:
            return None
        ih, iw = _grid_shape(inp)
        oh, ow = _grid_shape(out)
        if ih != oh or iw != ow:
            return None
        for r in range(ih):
            for c in range(iw):
                ci = inp[r][c]
                co = out[r][c]
                is_border = (r == 0 or r == ih-1 or c == 0 or c == iw-1)
                if is_border:
                    if ci in border_map and border_map[ci] != co:
                        return None
                    border_map[ci] = co
                else:
                    if ci in interior_map and interior_map[ci] != co:
                        return None
                    interior_map[ci] = co
    if not border_map and not interior_map:
        return None
    if border_map == interior_map:
        return None
    if all(k == v for k, v in {**border_map, **interior_map}.items()):
        return None
    return {'type': 'role_based', 'border': border_map, 'interior': interior_map}


def _apply_role_based(grid: Grid, rule: Dict) -> Grid:
    bm = rule['border']
    im = rule['interior']
    h, w = _grid_shape(grid)
    result = []
    for r in range(h):
        row = []
        for c in range(w):
            ci = grid[r][c]
            is_border = (r == 0 or r == h-1 or c == 0 or c == w-1)
            row.append(bm.get(ci, ci) if is_border else im.get(ci, ci))
        result.append(row)
    return result


# ─────────────────────────────────────────────────────────────
# VERIFICADOR
# ─────────────────────────────────────────────────────────────

def _verify_train(train_preds: List[Grid], train: List[Dict]) -> bool:
    """Verifica que todas las predicciones de train son exactas."""
    for pred, pair in zip(train_preds, train):
        gt = pair.get('output')
        if gt is None:
            continue
        if pred != gt:
            return False
    return True


# ─────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA — firma compatible con el runner
# ─────────────────────────────────────────────────────────────

def solve_structured_color_remap(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Firma compatible con el runner de ANDES REASONER.
    El runner llama: result = solver_fn(task)
    """
    train = task.get('train', [])
    test  = task.get('test', [])

    if not train or not test:
        return None

    # Verificar que todos los train tienen output
    for pair in train:
        if 'output' not in pair:
            return None

    # ── Estrategia 1: Swap de 2 colores ─────────────────────────────
    swap = _try_color_swap(train)
    if swap is not None:
        c1, c2   = swap
        mapping  = {c1: c2, c2: c1}
        tr_preds = [_apply_mapping(p['input'], mapping) for p in train]
        te_preds = [_apply_mapping(p['input'], mapping) for p in test]
        if _verify_train(tr_preds, train):
            return {
                'train_predictions': tr_preds,
                'test_predictions':  te_preds,
                'engine_mode': 'color_remap_swap',
                'rule': {'type': 'swap', 'c1': c1, 'c2': c2},
            }

    # ── Estrategia 2: Permutación global ────────────────────────────
    mapping = _try_global_permutation(train)
    if mapping is not None:
        tr_preds = [_apply_mapping(p['input'], mapping) for p in train]
        te_preds = [_apply_mapping(p['input'], mapping) for p in test]
        if _verify_train(tr_preds, train):
            return {
                'train_predictions': tr_preds,
                'test_predictions':  te_preds,
                'engine_mode': 'color_remap_global',
                'rule': {'type': 'global_permutation', 'mapping': mapping},
            }

    # ── Estrategia 3: Recolor de pocos colores ──────────────────────
    few = _try_recolor_few(train, max_changes=3)
    if few is not None and few != mapping:
        tr_preds = [_apply_mapping(p['input'], few) for p in train]
        te_preds = [_apply_mapping(p['input'], few) for p in test]
        if _verify_train(tr_preds, train):
            return {
                'train_predictions': tr_preds,
                'test_predictions':  te_preds,
                'engine_mode': 'color_remap_few',
                'rule': {'type': 'recolor_few', 'mapping': few},
            }

    # ── Estrategia 4: Rol borde/interior ────────────────────────────
    role = _try_role_based_mapping(train)
    if role is not None:
        tr_preds = [_apply_role_based(p['input'], role) for p in train]
        te_preds = [_apply_role_based(p['input'], role) for p in test]
        if _verify_train(tr_preds, train):
            return {
                'train_predictions': tr_preds,
                'test_predictions':  te_preds,
                'engine_mode': 'color_remap_role',
                'rule': role,
            }

    return None


# ─────────────────────────────────────────────────────────────
# TEST RÁPIDO
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    task_swap = {
        'train': [
            {'input': [[1,2,1],[2,1,2]], 'output': [[2,1,2],[1,2,1]]},
            {'input': [[1,1,2],[2,2,1]], 'output': [[2,2,1],[1,1,2]]},
        ],
        'test': [{'input': [[1,2,2],[1,1,2]]}],
    }
    r = solve_structured_color_remap(task_swap)
    print(f"Swap: {r['engine_mode'] if r else 'None'}")

    task_global = {
        'train': [
            {'input': [[0,1,2],[1,2,0]], 'output': [[1,2,0],[2,0,1]]},
            {'input': [[2,0,1],[0,1,2]], 'output': [[0,1,2],[1,2,0]]},
        ],
        'test': [{'input': [[0,0,1]]}],
    }
    r2 = solve_structured_color_remap(task_global)
    print(f"Global: {r2['engine_mode'] if r2 else 'None'}")
