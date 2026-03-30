# src/object_correspondence.py
"""
Fase 12: Object Correspondence Engine.

Objetivo:
extraer objetos y proponer correspondencias simples entre input y output
para habilitar razonamiento relacional y futuros solvers object-centric.
"""

from typing import List, Dict, Tuple, Optional
from collections import Counter


Grid = List[List[int]]
Point = Tuple[int, int]
BBox = Tuple[int, int, int, int]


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

            obj = {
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
                "centroid": (
                    sum(r for r, _ in cells) / len(cells),
                    sum(c for _, c in cells) / len(cells),
                ),
                "shape_signature": _shape_signature(cells),
                "cropped_shape": _crop_object_shape(cells, color),
            }
            objects.append(obj)

    return objects


def object_similarity(obj_a: Dict, obj_b: Dict) -> float:
    """
    Similaridad simple entre objetos.
    """
    score = 0.0

    if obj_a["color"] == obj_b["color"]:
        score += 0.25

    if obj_a["size"] == obj_b["size"]:
        score += 0.20
    else:
        size_ratio = min(obj_a["size"], obj_b["size"]) / max(obj_a["size"], obj_b["size"])
        score += 0.20 * size_ratio

    if (obj_a["bbox_h"], obj_a["bbox_w"]) == (obj_b["bbox_h"], obj_b["bbox_w"]):
        score += 0.15

    if obj_a["shape_signature"] == obj_b["shape_signature"]:
        score += 0.30

    # cercanía relativa de centroides
    dr = abs(obj_a["centroid"][0] - obj_b["centroid"][0])
    dc = abs(obj_a["centroid"][1] - obj_b["centroid"][1])
    centroid_penalty = min(0.10, 0.01 * (dr + dc))
    score += max(0.0, 0.10 - centroid_penalty)

    return round(score, 6)


def match_objects(input_objects: List[Dict], output_objects: List[Dict], threshold: float = 0.45) -> List[Dict]:
    """
    Emparejamiento greedy simple entre objetos input/output.
    """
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
    """
    Describe transformación básica entre dos objetos.
    """
    same_color = obj_in["color"] == obj_out["color"]
    same_size = obj_in["size"] == obj_out["size"]
    same_shape = obj_in["shape_signature"] == obj_out["shape_signature"]
    same_bbox = (obj_in["bbox_h"], obj_in["bbox_w"]) == (obj_out["bbox_h"], obj_out["bbox_w"])

    dx = obj_out["top"] - obj_in["top"]
    dy = obj_out["left"] - obj_in["left"]

    return {
        "same_color": same_color,
        "same_size": same_size,
        "same_shape": same_shape,
        "same_bbox_shape": same_bbox,
        "translated": same_shape and same_size and (dx != 0 or dy != 0),
        "dx": dx,
        "dy": dy,
        "recolored": (not same_color) and same_shape and same_size,
        "resized_bbox": not same_bbox,
        "size_delta": obj_out["size"] - obj_in["size"],
    }


def analyze_object_correspondence(input_grid: Grid, output_grid: Grid) -> Dict:
    """
    Analiza correspondencia global de objetos entre input y output.
    """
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
    """
    Resumen compacto utilizable por profiler, miner o futuros solvers.
    """
    transforms = analysis.get("transformations", [])

    translated = sum(1 for t in transforms if t["transformation"]["translated"])
    recolored = sum(1 for t in transforms if t["transformation"]["recolored"])
    same_shape = sum(1 for t in transforms if t["transformation"]["same_shape"])

    return {
        "n_input_objects": analysis.get("n_input_objects", 0),
        "n_output_objects": analysis.get("n_output_objects", 0),
        "matched_objects": analysis.get("matched", 0),
        "translated_matches": translated,
        "recolored_matches": recolored,
        "same_shape_matches": same_shape,
        "match_ratio": (
            analysis.get("matched", 0) / max(1, analysis.get("n_input_objects", 0))
        ),
    }