"""
ANDES REASONER - Object Correspondence Engine v2

Incluye:
- extracción y análisis de correspondencia
- matching objeto-a-objeto más robusto
- solver dinámico por traslación global de objetos
- solver dinámico por recolor de objetos
- solver dinámico por move+recolor
- solver dinámico por delete de objetos
- solver dinámico por selección de un solo objeto

Contrato dinámico:
{
    "train_predictions": [...],
    "test_predictions": [...],
    "solver_mode": "..."
}
o None
"""

from typing import List, Dict, Tuple, Optional, Any, Callable
from src.grid_ops import grid_to_list


Grid = List[List[int]]
Point = Tuple[int, int]
BBox = Tuple[int, int, int, int]


def _to_list(x):
    return grid_to_list(x)


def _neighbors4(r: int, c: int, h: int, w: int):
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            yield nr, nc


def _make_zero_grid(h: int, w: int) -> Grid:
    return [[0 for _ in range(w)] for _ in range(h)]


def _bbox_of_cells(cells: List[Point]) -> BBox:
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


def _crop_object_shape(cells: List[Point], color: int) -> Grid:
    r1, c1, r2, c2 = _bbox_of_cells(cells)
    h, w = r2 - r1 + 1, c2 - c1 + 1
    out = _make_zero_grid(h, w)
    for r, c in cells:
        out[r - r1][c - c1] = color
    return out


def _normalize_cells(cells: List[Point]) -> List[Point]:
    r1, c1, _, _ = _bbox_of_cells(cells)
    return sorted((r - r1, c - c1) for r, c in cells)


def _shape_signature(cells: List[Point]) -> Tuple[Tuple[int, int], ...]:
    return tuple(_normalize_cells(cells))


def extract_objects(grid: Grid, bg: int = 0) -> List[Dict]:
    h, w = len(grid), len(grid[0])
    visited = [[False] * w for _ in range(h)]
    objects = []

    for r in range(h):
        for c in range(w):
            if visited[r][c] or grid[r][c] == bg:
                continue

            color = grid[r][c]
            stack = [(r, c)]
            visited[r][c] = True
            cells = []

            while stack:
                cr, cc = stack.pop()
                cells.append((cr, cc))
                for nr, nc in _neighbors4(cr, cc, h, w):
                    if not visited[nr][nc] and grid[nr][nc] == color:
                        visited[nr][nc] = True
                        stack.append((nr, nc))

            bbox = _bbox_of_cells(cells)
            r1, c1, r2, c2 = bbox

            objects.append({
                "color": color,
                "cells": sorted(cells),
                "size": len(cells),
                "bbox": bbox,
                "bbox_h": r2 - r1 + 1,
                "bbox_w": c2 - c1 + 1,
                "top": r1,
                "left": c1,
                "bottom": r2,
                "right": c2,
                "shape_signature": _shape_signature(cells),
                "cropped_shape": _crop_object_shape(cells, color),
            })

    return objects


def object_similarity(obj_a: Dict, obj_b: Dict) -> float:
    score = 0.0

    if obj_a["shape_signature"] == obj_b["shape_signature"]:
        score += 0.45

    if obj_a["color"] == obj_b["color"]:
        score += 0.20

    if obj_a["size"] == obj_b["size"]:
        score += 0.15

    if (obj_a["bbox_h"], obj_a["bbox_w"]) == (obj_b["bbox_h"], obj_b["bbox_w"]):
        score += 0.10

    dr = abs(obj_a["top"] - obj_b["top"])
    dc = abs(obj_a["left"] - obj_b["left"])
    score += max(0.0, 0.10 - 0.01 * (dr + dc))

    return round(score, 6)


def match_objects(
    input_objects: List[Dict],
    output_objects: List[Dict],
    threshold: float = 0.45,
) -> List[Dict]:
    matches = []
    used_out = set()

    for i, obj_in in enumerate(input_objects):
        best_j = None
        best_score = -1.0

        for j, obj_out in enumerate(output_objects):
            if j in used_out:
                continue
            sim = object_similarity(obj_in, obj_out)
            if sim > best_score:
                best_score = sim
                best_j = j

        if best_j is not None and best_score >= threshold:
            used_out.add(best_j)
            matches.append({
                "input_index": i,
                "output_index": best_j,
                "score": best_score,
                "input_object": obj_in,
                "output_object": output_objects[best_j],
            })

    return matches


def describe_transformation(obj_in: Dict, obj_out: Dict) -> Dict:
    same_color = obj_in["color"] == obj_out["color"]
    same_size = obj_in["size"] == obj_out["size"]
    same_shape = obj_in["shape_signature"] == obj_out["shape_signature"]

    dx = obj_out["top"] - obj_in["top"]
    dy = obj_out["left"] - obj_in["left"]

    return {
        "same_color": same_color,
        "same_size": same_size,
        "same_shape": same_shape,
        "translated": same_shape and same_size and (dx != 0 or dy != 0),
        "dx": dx,
        "dy": dy,
        "recolored": (not same_color) and same_shape and same_size and dx == 0 and dy == 0,
        "move_recolor": same_shape and same_size,
    }


def analyze_object_correspondence(input_grid: Grid, output_grid: Grid) -> Dict:
    in_objs = extract_objects(input_grid)
    out_objs = extract_objects(output_grid)
    matches = match_objects(in_objs, out_objs)

    transformations = []
    for m in matches:
        desc = describe_transformation(m["input_object"], m["output_object"])
        transformations.append({
            "input_index": m["input_index"],
            "output_index": m["output_index"],
            "score": m["score"],
            "transformation": desc,
        })

    return {
        "n_input_objects": len(in_objs),
        "n_output_objects": len(out_objs),
        "matched": len(matches),
        "input_objects": in_objs,
        "output_objects": out_objs,
        "matches": matches,
        "transformations": transformations,
    }


def summarize_correspondence(analysis: Dict) -> Dict:
    transforms = analysis.get("transformations", [])
    translated = sum(1 for t in transforms if t["transformation"]["translated"])
    recolored = sum(1 for t in transforms if t["transformation"]["recolored"])
    return {
        "n_input_objects": analysis.get("n_input_objects", 0),
        "n_output_objects": analysis.get("n_output_objects", 0),
        "matched_objects": analysis.get("matched", 0),
        "translated_matches": translated,
        "recolored_matches": recolored,
        "match_ratio": analysis.get("matched", 0) / max(1, analysis.get("n_input_objects", 0)),
    }


def _paint_object(grid: Grid, obj: Dict, dx: int = 0, dy: int = 0, color: Optional[int] = None) -> None:
    h, w = len(grid), len(grid[0])
    paint_color = obj["color"] if color is None else color
    for r, c in obj["cells"]:
        nr, nc = r + dx, c + dy
        if 0 <= nr < h and 0 <= nc < w:
            grid[nr][nc] = paint_color


def _same_global_shape(inp: Grid, out: Grid) -> bool:
    return len(inp) == len(out) and len(inp[0]) == len(out[0])


def _pack(train_predictions, test_predictions, mode: str) -> Dict[str, Any]:
    return {
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "solver_mode": mode,
    }


def solve_object_translation_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    learned_dx = None
    learned_dy = None
    train_predictions = []

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if not _same_global_shape(inp, out):
            return None

        analysis = analyze_object_correspondence(inp, out)
        matches = analysis["matches"]
        if not matches:
            return None

        candidate_moves = []
        for m in matches:
            desc = describe_transformation(m["input_object"], m["output_object"])
            if not desc["same_shape"] or not desc["same_color"]:
                return None
            candidate_moves.append((desc["dx"], desc["dy"]))

        candidate_moves = list(set(candidate_moves))
        if len(candidate_moves) != 1:
            return None

        dx, dy = candidate_moves[0]

        if learned_dx is None:
            learned_dx, learned_dy = dx, dy
        elif (learned_dx, learned_dy) != (dx, dy):
            return None

        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in extract_objects(inp):
            _paint_object(pred, obj, dx=learned_dx, dy=learned_dy, color=obj["color"])

        if pred != out:
            return None

        train_predictions.append(pred)

    if learned_dx is None:
        return None

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in extract_objects(inp):
            _paint_object(pred, obj, dx=learned_dx, dy=learned_dy, color=obj["color"])
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, f"object_translation_{learned_dx}_{learned_dy}")


def solve_object_recolor_correspondence_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    learned_map = None
    train_predictions = []

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if not _same_global_shape(inp, out):
            return None

        analysis = analyze_object_correspondence(inp, out)
        matches = analysis["matches"]
        if not matches:
            return None

        local_map = {}
        for m in matches:
            obj_in = m["input_object"]
            obj_out = m["output_object"]
            if obj_in["shape_signature"] != obj_out["shape_signature"]:
                return None
            ic = obj_in["color"]
            oc = obj_out["color"]
            if ic in local_map and local_map[ic] != oc:
                return None
            local_map[ic] = oc

        if not local_map:
            return None

        if learned_map is None:
            learned_map = local_map
        elif learned_map != local_map:
            return None

        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in extract_objects(inp):
            new_color = learned_map.get(obj["color"], obj["color"])
            _paint_object(pred, obj, dx=0, dy=0, color=new_color)

        if pred != out:
            return None

        train_predictions.append(pred)

    if learned_map is None:
        return None

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in extract_objects(inp):
            new_color = learned_map.get(obj["color"], obj["color"])
            _paint_object(pred, obj, dx=0, dy=0, color=new_color)
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "object_recolor_correspondence")


def solve_object_move_recolor_correspondence_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    learned_rules = None
    train_predictions = []

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if not _same_global_shape(inp, out):
            return None

        analysis = analyze_object_correspondence(inp, out)
        matches = analysis["matches"]
        if not matches:
            return None

        local_rules = {}
        for m in matches:
            obj_in = m["input_object"]
            obj_out = m["output_object"]
            if obj_in["shape_signature"] != obj_out["shape_signature"]:
                return None

            key = (obj_in["color"], obj_in["shape_signature"])
            rule = (
                obj_out["top"] - obj_in["top"],
                obj_out["left"] - obj_in["left"],
                obj_out["color"],
            )

            if key in local_rules and local_rules[key] != rule:
                return None
            local_rules[key] = rule

        if learned_rules is None:
            learned_rules = local_rules
        elif learned_rules != local_rules:
            return None

        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in extract_objects(inp):
            key = (obj["color"], obj["shape_signature"])
            if key not in learned_rules:
                return None
            dx, dy, color = learned_rules[key]
            _paint_object(pred, obj, dx=dx, dy=dy, color=color)

        if pred != out:
            return None

        train_predictions.append(pred)

    if learned_rules is None:
        return None

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in extract_objects(inp):
            key = (obj["color"], obj["shape_signature"])
            if key not in learned_rules:
                return None
            dx, dy, color = learned_rules[key]
            _paint_object(pred, obj, dx=dx, dy=dy, color=color)
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "object_move_recolor_correspondence")


def solve_object_delete_correspondence_task(task: dict) -> Optional[Dict[str, Any]]:
    train = task["train"]
    keep_keys = None
    train_predictions = []

    for pair in train:
        inp = _to_list(pair["input"])
        out = _to_list(pair["output"])

        if not _same_global_shape(inp, out):
            return None

        in_objs = extract_objects(inp)
        out_objs = extract_objects(out)
        matches = match_objects(in_objs, out_objs)
        if not matches:
            return None

        local_keep = set()
        for m in matches:
            obj_in = m["input_object"]
            obj_out = m["output_object"]
            if obj_in["shape_signature"] != obj_out["shape_signature"]:
                return None
            if obj_in["color"] != obj_out["color"]:
                return None
            if obj_in["top"] != obj_out["top"] or obj_in["left"] != obj_out["left"]:
                return None
            local_keep.add((obj_in["color"], obj_in["shape_signature"]))

        if keep_keys is None:
            keep_keys = local_keep
        elif keep_keys != local_keep:
            return None

        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in in_objs:
            key = (obj["color"], obj["shape_signature"])
            if key in keep_keys:
                _paint_object(pred, obj)

        if pred != out:
            return None

        train_predictions.append(pred)

    if keep_keys is None:
        return None

    test_predictions = []
    for pair in task["test"]:
        inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
        pred = _make_zero_grid(len(inp), len(inp[0]))
        for obj in extract_objects(inp):
            key = (obj["color"], obj["shape_signature"])
            if key in keep_keys:
                _paint_object(pred, obj)
        test_predictions.append(pred)

    return _pack(train_predictions, test_predictions, "object_delete_correspondence")


def solve_single_object_selection_task(task: dict) -> Optional[Dict[str, Any]]:
    selectors = {
        "largest": lambda objs: max(objs, key=lambda o: o["size"]) if objs else None,
        "smallest": lambda objs: min(objs, key=lambda o: o["size"]) if objs else None,
        "topmost": lambda objs: min(objs, key=lambda o: (o["top"], o["left"])) if objs else None,
        "leftmost": lambda objs: min(objs, key=lambda o: (o["left"], o["top"])) if objs else None,
        "unique_color": lambda objs: (
            [o for o in objs if sum(1 for x in objs if x["color"] == o["color"]) == 1][0]
            if len([o for o in objs if sum(1 for x in objs if x["color"] == o["color"]) == 1]) == 1
            else None
        ),
    }

    for selector_name, selector_fn in selectors.items():
        train_predictions = []
        valid = True
        output_mode = None
        output_color = None

        for pair in task["train"]:
            inp = _to_list(pair["input"])
            out = _to_list(pair["output"])
            in_objs = extract_objects(inp)
            out_objs = extract_objects(out)

            if not in_objs or len(out_objs) != 1:
                valid = False
                break

            selected = selector_fn(in_objs)
            if selected is None:
                valid = False
                break

            out_obj = out_objs[0]
            if selected["shape_signature"] != out_obj["shape_signature"]:
                valid = False
                break

            if output_color is None:
                output_color = out_obj["color"]
            elif output_color != out_obj["color"]:
                valid = False
                break

            pred_same = _make_zero_grid(len(inp), len(inp[0]))
            _paint_object(pred_same, selected, color=output_color)

            pred_crop = _crop_object_shape(selected["cells"], output_color)

            if pred_same == out:
                if output_mode is None:
                    output_mode = "same_canvas"
                elif output_mode != "same_canvas":
                    valid = False
                    break
                train_predictions.append(pred_same)
            elif pred_crop == out:
                if output_mode is None:
                    output_mode = "cropped_bbox"
                elif output_mode != "cropped_bbox":
                    valid = False
                    break
                train_predictions.append(pred_crop)
            else:
                valid = False
                break

        if not valid or output_mode is None:
            continue

        test_predictions = []
        for pair in task["test"]:
            inp = _to_list(pair["input"] if isinstance(pair, dict) else pair)
            in_objs = extract_objects(inp)
            if not in_objs:
                return None

            selected = selector_fn(in_objs)
            if selected is None:
                return None

            if output_mode == "same_canvas":
                pred = _make_zero_grid(len(inp), len(inp[0]))
                _paint_object(pred, selected, color=output_color)
            else:
                pred = _crop_object_shape(selected["cells"], output_color)

            test_predictions.append(pred)

        return _pack(
            train_predictions,
            test_predictions,
            f"single_object_selection_{selector_name}_{output_mode}",
        )

    return None