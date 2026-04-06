"""
src/object_graph.py

Object-Centric Graph Representation for ARC.

Fase 16 – Relational Abstraction Layer.

Convierte una grilla en:
- Nodos = objetos
- Aristas = relaciones espaciales y semánticas

Permite:
- Razonamiento relacional
- Detección de movimientos
- Reordenamientos
- Correspondencias entre input y output
"""

from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
import math


Grid = List[List[int]]


# ============================================================
# Object Extraction (4-connected, same color)
# ============================================================

def extract_objects_4(grid: Grid) -> List[Dict[str, Any]]:
    h = len(grid)
    w = len(grid[0]) if h else 0

    visited = [[False] * w for _ in range(h)]
    objects = []

    def flood_fill(sr: int, sc: int):
        color = grid[sr][sc]
        stack = [(sr, sc)]
        visited[sr][sc] = True
        cells = []

        while stack:
            r, c = stack.pop()
            cells.append((r, c))

            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < h and 0 <= nc < w:
                    if not visited[nr][nc] and grid[nr][nc] == color:
                        visited[nr][nc] = True
                        stack.append((nr, nc))

        return cells

    for r in range(h):
        for c in range(w):
            if grid[r][c] == 0 or visited[r][c]:
                continue

            cells = flood_fill(r, c)

            rs = [x for x,_ in cells]
            cs = [y for _,y in cells]

            obj = {
                "id": len(objects),
                "color": grid[r][c],
                "cells": cells,
                "size": len(cells),
                "bbox": (min(rs), min(cs), max(rs), max(cs)),
                "centroid": (
                    sum(rs)/len(rs),
                    sum(cs)/len(cs)
                ),
            }

            objects.append(obj)

    return objects


# ============================================================
# Relation Computation
# ============================================================

def compute_relations(objects: List[Dict[str, Any]]) -> Dict[int, Dict[str, List[int]]]:
    """
    Construye relaciones espaciales entre objetos.
    """

    relations = defaultdict(lambda: {
        "left_of": [],
        "right_of": [],
        "above": [],
        "below": [],
        "overlaps": [],
        "same_color": [],
        "same_size": [],
    })

    for i, obj_a in enumerate(objects):
        for j, obj_b in enumerate(objects):
            if i == j:
                continue

            a_r1, a_c1, a_r2, a_c2 = obj_a["bbox"]
            b_r1, b_c1, b_r2, b_c2 = obj_b["bbox"]

            # Spatial relations
            if a_c2 < b_c1:
                relations[i]["left_of"].append(j)
            if a_c1 > b_c2:
                relations[i]["right_of"].append(j)
            if a_r2 < b_r1:
                relations[i]["above"].append(j)
            if a_r1 > b_r2:
                relations[i]["below"].append(j)

            # Overlap
            if not (a_c2 < b_c1 or a_c1 > b_c2 or a_r2 < b_r1 or a_r1 > b_r2):
                relations[i]["overlaps"].append(j)

            # Semantic relations
            if obj_a["color"] == obj_b["color"]:
                relations[i]["same_color"].append(j)

            if obj_a["size"] == obj_b["size"]:
                relations[i]["same_size"].append(j)

    return relations


# ============================================================
# Graph Builder
# ============================================================

def build_object_graph(grid: Grid) -> Dict[str, Any]:
    """
    Construye grafo completo:
    {
        "objects": [...],
        "relations": {...}
    }
    """
    objects = extract_objects_4(grid)
    relations = compute_relations(objects)

    return {
        "objects": objects,
        "relations": relations,
    }


# ============================================================
# Graph Comparison (Input vs Output)
# ============================================================

def match_objects_by_color_and_size(
    graph_in: Dict[str, Any],
    graph_out: Dict[str, Any]
) -> List[Tuple[int, int]]:
    """
    Empareja objetos input-output por (color, size).
    Devuelve lista de pares (id_in, id_out).
    """

    matches = []

    used_out = set()

    for obj_in in graph_in["objects"]:
        for obj_out in graph_out["objects"]:
            if obj_out["id"] in used_out:
                continue

            if (
                obj_in["color"] == obj_out["color"]
                and obj_in["size"] == obj_out["size"]
            ):
                matches.append((obj_in["id"], obj_out["id"]))
                used_out.add(obj_out["id"])
                break

    return matches


def detect_object_translations(
    graph_in: Dict[str, Any],
    graph_out: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Detecta desplazamientos entre objetos emparejados.
    """

    matches = match_objects_by_color_and_size(graph_in, graph_out)
    translations = []

    for id_in, id_out in matches:
        obj_in = graph_in["objects"][id_in]
        obj_out = graph_out["objects"][id_out]

        dx = obj_out["centroid"][0] - obj_in["centroid"][0]
        dy = obj_out["centroid"][1] - obj_in["centroid"][1]

        translations.append({
            "id_in": id_in,
            "id_out": id_out,
            "dx": dx,
            "dy": dy,
        })

    return translations


# ============================================================
# Utility Debug
# ============================================================

def summarize_graph(graph: Dict[str, Any]) -> Dict[str, Any]:
    """
    Resumen compacto útil para debugging.
    """
    return {
        "n_objects": len(graph["objects"]),
        "colors": sorted(set(o["color"] for o in graph["objects"])),
        "sizes": sorted(o["size"] for o in graph["objects"]),
    }