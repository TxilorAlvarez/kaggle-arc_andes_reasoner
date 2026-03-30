"""
ANDES REASONER - Object Engine

Motor dinámico de correspondencia objeto-a-objeto.

Objetivo:
inferir transformaciones consistentes entre objetos de input y output
usando reglas por:
- shape
- color
- traslación
- recolor
- eliminación

Mantiene el entrypoint:
    solve_object_mapping_by_color_task(task)

aunque internamente ya no se limita solo a reglas por color.
"""

from typing import Dict, List, Optional, Tuple, Any
from src.grid_ops import grid_to_list
from src.objects import find_objects


# ============================================================
# BASIC OBJECT FEATURES
# ============================================================

def _get_shape(obj) -> Tuple[Tuple[int, int], ...]:
    pixels = obj["pixels"]
    min_r = min(r for r, c in pixels)
    min_c = min(c for r, c in pixels)
    return tuple(sorted((r - min_r, c - min_c) for r, c in pixels))


def _get_top_left(obj) -> Tuple[int, int]:
    pixels = obj["pixels"]
    return min(r for r, c in pixels), min(c for r, c in pixels)


def _get_size(obj) -> int:
    return len(obj["pixels"])


def _get_signature_shape(obj) -> Tuple[Any, ...]:
    """
    Firma basada en shape + size.
    """
    return (_get_shape(obj), _get_size(obj))


def _get_signature_color(obj) -> Tuple[Any, ...]:
    """
    Firma basada en color + shape + size.
    """
    return (obj["color"], _get_shape(obj), _get_size(obj))


def _translation_between(in_obj, out_obj) -> Tuple[int, int]:
    r1, c1 = _get_top_left(in_obj)
    r2, c2 = _get_top_left(out_obj)
    return (r2 - r1, c2 - c1)


def _same_shape(in_obj, out_obj) -> bool:
    return _get_shape(in_obj) == _get_shape(out_obj)


def _candidate_distance(in_obj, out_obj) -> int:
    """
    Distancia Manhattan entre top-lefts para elegir mejor match.
    """
    r1, c1 = _get_top_left(in_obj)
    r2, c2 = _get_top_left(out_obj)
    return abs(r2 - r1) + abs(c2 - c1)


# ============================================================
# PAINTING
# ============================================================

def _paint_object(grid, obj, dr: int, dc: int, new_color: int):
    h, w = len(grid), len(grid[0])
    for r, c in obj["pixels"]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            grid[nr][nc] = new_color


# ============================================================
# MATCHING
# ============================================================

def _best_matching_output_object(in_obj, out_objs: List[dict]) -> Optional[dict]:
    """
    Busca el mejor candidato en output preservando shape exacta.
    Entre varios, elige el más cercano por top-left.
    """
    candidates = [o for o in out_objs if _same_shape(in_obj, o)]
    if not candidates:
        return None

    candidates.sort(key=lambda o: (_candidate_distance(in_obj, o), o["color"]))
    return candidates[0]


def _extract_rule(in_obj, out_obj) -> Tuple[str, int, int, int]:
    """
    Devuelve una regla de la forma:
      ("move_recolor", dr, dc, new_color)
    """
    if out_obj is None:
        return ("delete", 0, 0, 0)

    dr, dc = _translation_between(in_obj, out_obj)
    new_color = out_obj["color"]
    return ("move_recolor", dr, dc, new_color)


# ============================================================
# RULE LEARNING
# ============================================================

def _learn_rules_by_key(
    train_pairs: List[Tuple[List[dict], List[dict]]],
    key_fn,
) -> Optional[Dict[Any, Tuple[str, int, int, int]]]:
    """
    Intenta aprender una regla consistente por clave:
    - key_fn = firma por shape
    - key_fn = firma por color+shape
    etc.
    """
    global_rules: Dict[Any, Tuple[str, int, int, int]] = {}

    for in_objs, out_objs in train_pairs:
        local_rules: Dict[Any, Tuple[str, int, int, int]] = {}

        for in_obj in in_objs:
            key = key_fn(in_obj)
            matched = _best_matching_output_object(in_obj, out_objs)
            rule = _extract_rule(in_obj, matched)

            if key not in local_rules:
                local_rules[key] = rule
            else:
                if local_rules[key] != rule:
                    return None

        # Consistencia global entre ejemplos
        for key, rule in local_rules.items():
            if key in global_rules:
                if global_rules[key] != rule:
                    return None
            else:
                global_rules[key] = rule

    if not global_rules:
        return None

    return global_rules


def _apply_rules_to_test(
    test_input,
    rules: Dict[Any, Tuple[str, int, int, int]],
    key_fn,
) -> List[List[int]]:
    in_grid = grid_to_list(test_input)
    h, w = len(in_grid), len(in_grid[0])
    out_grid = [[0 for _ in range(w)] for _ in range(h)]

    test_objs = find_objects(in_grid)
    test_objs.sort(key=lambda o: len(o["pixels"]), reverse=True)

    for obj in test_objs:
        key = key_fn(obj)
        rule = rules.get(key)

        # Si no hay regla explícita, fallback conservador: copiar igual
        if rule is None:
            rule = ("move_recolor", 0, 0, obj["color"])

        mode, dr, dc, new_color = rule

        if mode == "delete":
            continue

        _paint_object(out_grid, obj, dr, dc, new_color)

    return out_grid


# ============================================================
# MAIN SOLVER
# ============================================================

def solve_object_mapping_by_color_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Motor de correspondencia de objetos.

    Estrategia:
    1. Requiere same-shape grid input/output por ahora.
    2. Extrae objetos en train.
    3. Intenta aprender primero reglas por shape.
    4. Si falla, intenta reglas por color+shape.
    5. Aplica la regla aprendida a test.
    """
    # Restricción actual: mismo tamaño global input/output
    for ex in task["train"]:
        in_g = ex["input"]
        out_g = ex["output"]
        if len(in_g) != len(out_g) or len(in_g[0]) != len(out_g[0]):
            return None

    train_pairs = []
    for ex in task["train"]:
        in_objs = find_objects(ex["input"])
        out_objs = find_objects(ex["output"])
        train_pairs.append((in_objs, out_objs))

    # ---------------------------------------------------------
    # Intento 1: regla por SHAPE
    # ---------------------------------------------------------
    rules = _learn_rules_by_key(train_pairs, _get_signature_shape)
    key_fn = _get_signature_shape

    # ---------------------------------------------------------
    # Intento 2: regla por COLOR+SHAPE
    # ---------------------------------------------------------
    if rules is None:
        rules = _learn_rules_by_key(train_pairs, _get_signature_color)
        key_fn = _get_signature_color

    if rules is None:
        return None

    predictions = []
    for test_in in task["test"]:
        pred = _apply_rules_to_test(test_in, rules, key_fn)
        predictions.append(pred)

    return predictions