# src/solvers/object_correspondence.py
from typing import Optional, List, Dict

from src.object_correspondence import (
    analyze_object_correspondence,
    extract_objects,
)


def _to_raw(grid_input):
    return grid_input.grid if hasattr(grid_input, "grid") else grid_input


def _make_zero_grid(h: int, w: int):
    return [[0 for _ in range(w)] for _ in range(h)]


def _render_translated_object(obj: Dict, dx: int, dy: int, h: int, w: int) -> Optional[List[List[int]]]:
    out = _make_zero_grid(h, w)
    for r, c in obj["cells"]:
        nr, nc = r + dx, c + dy
        if not (0 <= nr < h and 0 <= nc < w):
            return None
        out[nr][nc] = obj["color"]
    return out


def _render_recolored_object(obj: Dict, new_color: int) -> List[List[int]]:
    r1, c1, r2, c2 = obj["bbox"]
    h, w = r2 - r1 + 1, c2 - c1 + 1
    out = _make_zero_grid(h, w)
    for r, c in obj["cells"]:
        out[r - r1][c - c1] = new_color
    return out


def _infer_translation_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    inferred_dx = None
    inferred_dy = None
    selection_mode = None

    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        analysis = analyze_object_correspondence(inp, out)
        transforms = analysis["transformations"]

        # buscar una sola correspondencia clara y trasladada
        translated = [t for t in transforms if t["transformation"]["translated"]]

        if len(translated) != 1:
            return None

        t = translated[0]
        dx = t["transformation"]["dx"]
        dy = t["transformation"]["dy"]

        in_objs = analysis["input_objects"]
        out_objs = analysis["output_objects"]

        in_obj = in_objs[t["input_index"]]
        out_obj = out_objs[t["output_index"]]

        # output debe ser solo ese objeto movido y nada más
        if len(out_objs) != 1:
            return None

        if inferred_dx is None:
            inferred_dx = dx
            inferred_dy = dy
        elif inferred_dx != dx or inferred_dy != dy:
            return None

        # heurística de selección
        all_in = extract_objects(inp)
        if not all_in:
            return None

        largest = max(all_in, key=lambda o: o["size"])
        smallest = min(all_in, key=lambda o: o["size"])

        if in_obj["cells"] == largest["cells"]:
            mode = "largest"
        elif in_obj["cells"] == smallest["cells"]:
            mode = "smallest"
        else:
            return None

        if selection_mode is None:
            selection_mode = mode
        elif selection_mode != mode:
            return None

    return {
        "mode": selection_mode,
        "dx": inferred_dx,
        "dy": inferred_dy,
    }


def _infer_recolor_rule(train_pairs: List[Dict]) -> Optional[Dict]:
    selection_mode = None
    new_color = None

    for pair in train_pairs:
        inp = pair["input"]
        out = pair["output"]

        in_objs = extract_objects(inp)
        out_objs = extract_objects(out)

        if len(out_objs) != 1 or not in_objs:
            return None

        out_obj = out_objs[0]

        largest = max(in_objs, key=lambda o: o["size"])
        smallest = min(in_objs, key=lambda o: o["size"])

        candidate_modes = []
        if largest["shape_signature"] == out_obj["shape_signature"]:
            candidate_modes.append(("largest", largest))
        if smallest["shape_signature"] == out_obj["shape_signature"]:
            candidate_modes.append(("smallest", smallest))

        if len(candidate_modes) != 1:
            return None

        mode, obj = candidate_modes[0]

        if obj["color"] == out_obj["color"]:
            return None

        if selection_mode is None:
            selection_mode = mode
        elif selection_mode != mode:
            return None

        if new_color is None:
            new_color = out_obj["color"]
        elif new_color != out_obj["color"]:
            return None

    return {
        "mode": selection_mode,
        "new_color": new_color,
    }


def solve_object_translation_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Aprende si el output consiste en trasladar el objeto largest/smallest
    por un delta fijo.
    """
    train_pairs = [{"input": _to_raw(p["input"]), "output": _to_raw(p["output"])} for p in task["train"]]

    rule = _infer_translation_rule(train_pairs)
    if rule is None:
        return None

    mode = rule["mode"]
    dx = rule["dx"]
    dy = rule["dy"]

    preds = []
    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        objs = extract_objects(inp)
        if not objs:
            return None

        if mode == "largest":
            obj = max(objs, key=lambda o: o["size"])
        elif mode == "smallest":
            obj = min(objs, key=lambda o: o["size"])
        else:
            return None

        h, w = len(inp), len(inp[0])
        pred = _render_translated_object(obj, dx, dy, h, w)
        if pred is None:
            return None
        preds.append(pred)

    return preds


def solve_object_recolor_correspondence_task(task: dict) -> Optional[List[List[List[int]]]]:
    """
    Aprende si el output consiste en seleccionar largest/smallest
    y recolorearlo con un color fijo inferido.
    """
    train_pairs = [{"input": _to_raw(p["input"]), "output": _to_raw(p["output"])} for p in task["train"]]

    rule = _infer_recolor_rule(train_pairs)
    if rule is None:
        return None

    mode = rule["mode"]
    new_color = rule["new_color"]

    preds = []
    for pair in task["test"]:
        inp = _to_raw(pair["input"])
        objs = extract_objects(inp)
        if not objs:
            return None

        if mode == "largest":
            obj = max(objs, key=lambda o: o["size"])
        elif mode == "smallest":
            obj = min(objs, key=lambda o: o["size"])
        else:
            return None

        preds.append(_render_recolored_object(obj, new_color))

    return preds