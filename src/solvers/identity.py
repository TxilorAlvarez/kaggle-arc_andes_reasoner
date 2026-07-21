# identity.py
# Solver ARC/Kaggle más robusto basado en validación sobre train.
# Autor: versión extendida para tareas ARC.
#
# Uso esperado:
#   predictions = solve_task(task)
# donde task tiene:
#   {
#       "train": [{"input": ..., "output": ...}, ...],
#       "test":  [{"input": ...}, ...]
#   }
#
# Devuelve:
#   [
#       [[...], [...]],   # predicción para test[0]
#       ...
#   ]
#
# Si ningún solver encaja, devuelve una predicción fallback tipo identidad.

import numpy as np
from collections import Counter, defaultdict
from itertools import product


# ============================================================
# Utilidades básicas
# ============================================================

def as_np(grid):
    return np.array(grid, dtype=int)


def to_list(grid):
    return np.array(grid, dtype=int).tolist()


def same(a, b):
    a = np.array(a, dtype=int)
    b = np.array(b, dtype=int)
    return a.shape == b.shape and np.array_equal(a, b)


def grid_shape(grid):
    return np.array(grid).shape


def colors(grid):
    return sorted(set(np.array(grid, dtype=int).flatten().tolist()))


def color_counts(grid):
    vals, counts = np.unique(np.array(grid, dtype=int), return_counts=True)
    return dict(zip(vals.tolist(), counts.tolist()))


def most_common_color(grid):
    cnt = color_counts(grid)
    return max(cnt.items(), key=lambda kv: kv[1])[0]


def background_candidates(grid):
    """
    ARC frecuentemente usa 0 como fondo, pero no siempre.
    Probamos 0, color más frecuente y todos los colores presentes.
    """
    g = as_np(grid)
    cands = [0, most_common_color(g)]
    cands += colors(g)
    out = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


def bbox_non_bg(grid, bg=0):
    """
    Bounding box de todo lo que no sea bg.
    Devuelve None si no hay contenido.
    """
    g = as_np(grid)
    mask = g != bg
    if not np.any(mask):
        return None
    rs, cs = np.where(mask)
    return int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1


def crop_bbox(grid, bg=0):
    g = as_np(grid)
    bb = bbox_non_bg(g, bg)
    if bb is None:
        return g.copy()
    r1, r2, c1, c2 = bb
    return g[r1:r2, c1:c2].copy()


def pad_to_shape(grid, shape, fill=0):
    g = as_np(grid)
    h, w = g.shape
    H, W = shape
    out = np.full((H, W), fill, dtype=int)
    out[:min(h, H), :min(w, W)] = g[:min(h, H), :min(w, W)]
    return out


# ============================================================
# Transformaciones geométricas
# ============================================================

def geom_transforms(grid):
    """
    Devuelve transformaciones geométricas comunes.
    """
    g = as_np(grid)
    return {
        "identity": g,
        "rot90": np.rot90(g, 1),
        "rot180": np.rot90(g, 2),
        "rot270": np.rot90(g, 3),
        "flipud": np.flipud(g),
        "fliplr": np.fliplr(g),
        "transpose": g.T,
        "anti_transpose": np.flipud(np.fliplr(g)).T,
    }


def apply_geom(grid, name):
    return geom_transforms(grid)[name]


def learn_color_map(src, dst):
    """
    Aprende un mapeo color-a-color de src a dst.
    Requiere misma forma.
    Si un color de src corresponde a dos colores distintos de dst, falla.
    """
    src = as_np(src)
    dst = as_np(dst)
    if src.shape != dst.shape:
        return None

    mapping = {}
    for a, b in zip(src.flatten(), dst.flatten()):
        a = int(a)
        b = int(b)
        if a in mapping and mapping[a] != b:
            return None
        mapping[a] = b
    return mapping


def merge_color_maps(maps):
    """
    Une varios mapeos si no hay contradicción.
    """
    merged = {}
    for mp in maps:
        if mp is None:
            return None
        for k, v in mp.items():
            if k in merged and merged[k] != v:
                return None
            merged[k] = v
    return merged


def apply_color_map(grid, mapping, default_keep=True):
    g = as_np(grid)
    out = g.copy()
    for c in np.unique(g):
        c = int(c)
        if c in mapping:
            out[g == c] = mapping[c]
        elif not default_keep:
            return None
    return out


# ============================================================
# Componentes conectados / objetos
# ============================================================

def connected_components(grid, bg=0, connectivity=4):
    """
    Extrae componentes conectados de píxeles != bg.
    Devuelve lista de dicts:
      {
        "color": color dominante o único,
        "cells": [(r,c), ...],
        "bbox": (r1,r2,c1,c2),
        "crop": subgrid,
        "mask": máscara local
      }
    """
    g = as_np(grid)
    h, w = g.shape
    seen = np.zeros((h, w), dtype=bool)
    comps = []

    if connectivity == 8:
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1)]
    else:
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for r in range(h):
        for c in range(w):
            if seen[r, c] or g[r, c] == bg:
                continue

            stack = [(r, c)]
            seen[r, c] = True
            cells = []

            while stack:
                rr, cc = stack.pop()
                cells.append((rr, cc))
                for dr, dc in dirs:
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        if not seen[nr, nc] and g[nr, nc] != bg:
                            seen[nr, nc] = True
                            stack.append((nr, nc))

            rs = [p[0] for p in cells]
            cs = [p[1] for p in cells]
            r1, r2 = min(rs), max(rs) + 1
            c1, c2 = min(cs), max(cs) + 1
            crop = g[r1:r2, c1:c2].copy()

            local_mask = np.zeros((r2 - r1, c2 - c1), dtype=bool)
            comp_colors = []
            for rr, cc in cells:
                local_mask[rr - r1, cc - c1] = True
                comp_colors.append(int(g[rr, cc]))

            dominant = Counter(comp_colors).most_common(1)[0][0]

            comps.append({
                "color": dominant,
                "cells": cells,
                "area": len(cells),
                "bbox": (r1, r2, c1, c2),
                "bbox_area": (r2 - r1) * (c2 - c1),
                "crop": crop,
                "mask": local_mask,
            })

    comps.sort(key=lambda x: (x["bbox"][0], x["bbox"][2], x["area"]))
    return comps


def component_crop_only(grid, comp, bg=0):
    """
    Crop de un componente dejando bg fuera de la máscara local.
    """
    crop = comp["crop"].copy()
    mask = comp["mask"]
    out = np.full(crop.shape, bg, dtype=int)
    out[mask] = crop[mask]
    return out


# ============================================================
# Paneles / separadores
# ============================================================

def uniform_line_color(arr):
    """
    Si arr es uniforme, devuelve el color. Si no, None.
    """
    arr = np.array(arr, dtype=int)
    if arr.size == 0:
        return None
    first = int(arr.flat[0])
    if np.all(arr == first):
        return first
    return None


def separator_candidates(grid):
    """
    Busca colores que aparecen en filas/columnas totalmente uniformes.
    """
    g = as_np(grid)
    h, w = g.shape
    cands = set()

    for r in range(h):
        c = uniform_line_color(g[r, :])
        if c is not None:
            cands.add(c)

    for c in range(w):
        col = uniform_line_color(g[:, c])
        if col is not None:
            cands.add(col)

    return sorted(cands)


def extract_panels(grid, sep_color=None, allow_all_uniform=True, min_panel_area=1):
    """
    Extrae subpaneles partiendo por filas/columnas separadoras.

    sep_color:
      - None: usa cualquier fila/columna uniforme como separador.
      - int: usa solo filas/columnas uniformes de ese color.

    allow_all_uniform:
      - Si True y sep_color=None, cualquier línea uniforme separa.
      - Si False, requiere sep_color.
    """
    g = as_np(grid)
    h, w = g.shape

    row_sep = []
    col_sep = []

    for r in range(h):
        c = uniform_line_color(g[r, :])
        is_sep = False
        if sep_color is not None:
            is_sep = (c == sep_color)
        elif allow_all_uniform:
            is_sep = (c is not None)
        row_sep.append(is_sep)

    for cidx in range(w):
        c = uniform_line_color(g[:, cidx])
        is_sep = False
        if sep_color is not None:
            is_sep = (c == sep_color)
        elif allow_all_uniform:
            is_sep = (c is not None)
        col_sep.append(is_sep)

    if not any(row_sep) and not any(col_sep):
        return None

    if all(row_sep) or all(col_sep):
        return None

    row_splits = [-1] + [i for i, v in enumerate(row_sep) if v] + [h]
    col_splits = [-1] + [i for i, v in enumerate(col_sep) if v] + [w]

    panels = []
    boxes = []

    for i in range(len(row_splits) - 1):
        for j in range(len(col_splits) - 1):
            r1, r2 = row_splits[i] + 1, row_splits[i + 1]
            c1, c2 = col_splits[j] + 1, col_splits[j + 1]

            if r2 > r1 and c2 > c1:
                area = (r2 - r1) * (c2 - c1)
                if area >= min_panel_area:
                    panels.append(g[r1:r2, c1:c2].copy())
                    boxes.append((r1, r2, c1, c2))

    if not panels:
        return None

    return {
        "panels": panels,
        "boxes": boxes,
        "sep_color": sep_color,
    }


def extract_panels_variants(grid):
    """
    Genera varias extracciones posibles de paneles.
    """
    g = as_np(grid)
    variants = []

    # Variante flexible: cualquier línea uniforme.
    v = extract_panels(g, sep_color=None, allow_all_uniform=True)
    if v is not None:
        variants.append(v)

    # Variantes por color separador.
    for c in separator_candidates(g):
        v = extract_panels(g, sep_color=c, allow_all_uniform=False)
        if v is not None:
            variants.append(v)

    # Quitar duplicados por boxes.
    unique = []
    seen = set()
    for v in variants:
        key = tuple(v["boxes"])
        if key not in seen:
            seen.add(key)
            unique.append(v)

    return unique


def overlay_panels(panels, bg=0, order="normal", conflict="last"):
    """
    Superpone paneles del mismo tamaño.

    conflict:
      - "last": el último color no-bg gana.
      - "first": el primer color no-bg gana.
      - "max": gana color máximo entre no-bg.
      - "min": gana color mínimo entre no-bg.
    """
    if not panels:
        return None

    panels = [as_np(p) for p in panels]
    shape = panels[0].shape
    if any(p.shape != shape for p in panels):
        return None

    ps = panels if order == "normal" else list(reversed(panels))

    if conflict in ("last", "first"):
        out = np.full(shape, bg, dtype=int)
        filled = np.zeros(shape, dtype=bool)

        for p in ps:
            mask = p != bg
            if conflict == "last":
                out[mask] = p[mask]
            else:
                put = mask & (~filled)
                out[put] = p[put]
                filled |= put

        return out

    if conflict in ("max", "min"):
        out = np.full(shape, bg, dtype=int)
        for r in range(shape[0]):
            for c in range(shape[1]):
                vals = [int(p[r, c]) for p in ps if int(p[r, c]) != bg]
                if vals:
                    out[r, c] = max(vals) if conflict == "max" else min(vals)
        return out

    return None


# ============================================================
# Escalado
# ============================================================

def upscale(grid, sy, sx):
    g = as_np(grid)
    return np.kron(g, np.ones((sy, sx), dtype=int))


def downscale_uniform(grid, sy, sx):
    """
    Reduce una grilla si cada bloque sy*sx es uniforme.
    Si algún bloque no es uniforme, falla.
    """
    g = as_np(grid)
    h, w = g.shape
    if h % sy != 0 or w % sx != 0:
        return None

    H, W = h // sy, w // sx
    out = np.zeros((H, W), dtype=int)

    for r in range(H):
        for c in range(W):
            block = g[r * sy:(r + 1) * sy, c * sx:(c + 1) * sx]
            if not np.all(block == block[0, 0]):
                return None
            out[r, c] = block[0, 0]

    return out


# ============================================================
# Framework de candidatos
# ============================================================

def validate_candidate(task, predictor):
    """
    predictor(input_grid) -> np.array o None.
    Requiere que coincida exactamente con todos los train outputs.
    """
    for ex in task.get("train", []):
        x = as_np(ex["input"])
        y = as_np(ex["output"])
        pred = predictor(x)
        if pred is None or not same(pred, y):
            return False
    return True


def predict_tests(task, predictor):
    preds = []
    for ex in task.get("test", []):
        pred = predictor(as_np(ex["input"]))
        if pred is None:
            return None
        preds.append(to_list(pred))
    return preds


def unique_predictions(predictions):
    """
    Elimina predicciones duplicadas.
    """
    out = []
    seen = set()
    for predset in predictions:
        key = repr(predset)
        if key not in seen:
            seen.add(key)
            out.append(predset)
    return out


# ============================================================
# Solvers específicos
# ============================================================

def solver_identity(task):
    def predictor(x):
        return x.copy()

    if validate_candidate(task, predictor):
        return predict_tests(task, predictor)
    return None


def solver_geometric(task):
    """
    Busca una transformación geométrica fija.
    """
    names = list(geom_transforms(np.array([[1]])).keys())

    for name in names:
        def predictor(x, name=name):
            return apply_geom(x, name)

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


def solver_color_map(task):
    """
    Mapeo de colores sin cambiar geometría.
    """
    maps = []
    for ex in task.get("train", []):
        x = as_np(ex["input"])
        y = as_np(ex["output"])
        if x.shape != y.shape:
            return None
        mp = learn_color_map(x, y)
        if mp is None:
            return None
        maps.append(mp)

    merged = merge_color_maps(maps)
    if merged is None:
        return None

    def predictor(x):
        return apply_color_map(x, merged, default_keep=True)

    if validate_candidate(task, predictor):
        return predict_tests(task, predictor)

    return None


def solver_geom_plus_color_map(task):
    """
    Transformación geométrica fija + mapeo de colores.
    """
    names = list(geom_transforms(np.array([[1]])).keys())

    for name in names:
        maps = []
        ok = True

        for ex in task.get("train", []):
            x = apply_geom(as_np(ex["input"]), name)
            y = as_np(ex["output"])

            if x.shape != y.shape:
                ok = False
                break

            mp = learn_color_map(x, y)
            if mp is None:
                ok = False
                break
            maps.append(mp)

        if not ok:
            continue

        merged = merge_color_maps(maps)
        if merged is None:
            continue

        def predictor(x, name=name, merged=merged):
            gx = apply_geom(x, name)
            return apply_color_map(gx, merged, default_keep=True)

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


def solver_crop_bbox(task):
    """
    Crop del bounding box de elementos no-fondo.
    Prueba diferentes fondos.
    """
    # Probar fondos derivados del primer ejemplo y algunos universales.
    first = task.get("train", [{}])[0].get("input", [[0]])
    bg_cands = background_candidates(first)

    for bg in bg_cands:
        def predictor(x, bg=bg):
            return crop_bbox(x, bg=bg)

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


def solver_upscale(task):
    """
    Detecta escalado entero exacto input -> output.
    """
    ratios = []

    for ex in task.get("train", []):
        x = as_np(ex["input"])
        y = as_np(ex["output"])
        hx, wx = x.shape
        hy, wy = y.shape

        if hy % hx != 0 or wy % wx != 0:
            return None

        sy, sx = hy // hx, wy // wx
        if sy < 1 or sx < 1:
            return None

        ratios.append((sy, sx))

    if not ratios or len(set(ratios)) != 1:
        return None

    sy, sx = ratios[0]

    def predictor(x, sy=sy, sx=sx):
        return upscale(x, sy, sx)

    if validate_candidate(task, predictor):
        return predict_tests(task, predictor)

    return None


def solver_downscale_uniform(task):
    """
    Detecta reducción por bloques uniformes output = downscale(input).
    """
    ratios = []

    for ex in task.get("train", []):
        x = as_np(ex["input"])
        y = as_np(ex["output"])
        hx, wx = x.shape
        hy, wy = y.shape

        if hx % hy != 0 or wx % wy != 0:
            return None

        sy, sx = hx // hy, wx // wy
        if sy < 1 or sx < 1:
            return None

        reduced = downscale_uniform(x, sy, sx)
        if reduced is None or not same(reduced, y):
            return None

        ratios.append((sy, sx))

    if not ratios or len(set(ratios)) != 1:
        return None

    sy, sx = ratios[0]

    def predictor(x, sy=sy, sx=sx):
        return downscale_uniform(x, sy, sx)

    if validate_candidate(task, predictor):
        return predict_tests(task, predictor)

    return None


def solver_component_selection(task):
    """
    Selecciona un objeto/componente cuyo crop coincide con el output.
    Aprende criterio simple:
      - índice
      - mayor área
      - menor área
      - mayor bbox
      - menor bbox
      - color específico
    """
    bg_options = background_candidates(task.get("train", [{}])[0].get("input", [[0]]))
    connectivities = [4, 8]

    selector_specs = []

    for bg in bg_options:
        for conn in connectivities:
            specs_for_all = []

            for ex in task.get("train", []):
                x = as_np(ex["input"])
                y = as_np(ex["output"])
                comps = connected_components(x, bg=bg, connectivity=conn)
                matches = []

                for idx, comp in enumerate(comps):
                    raw_crop = comp["crop"]
                    masked_crop = component_crop_only(x, comp, bg=bg)

                    if same(raw_crop, y):
                        matches.append(("index_raw", idx))
                        matches.append(("color_raw", comp["color"]))
                        if comp["area"] == max(c["area"] for c in comps):
                            matches.append(("largest_area_raw", None))
                        if comp["area"] == min(c["area"] for c in comps):
                            matches.append(("smallest_area_raw", None))
                        if comp["bbox_area"] == max(c["bbox_area"] for c in comps):
                            matches.append(("largest_bbox_raw", None))
                        if comp["bbox_area"] == min(c["bbox_area"] for c in comps):
                            matches.append(("smallest_bbox_raw", None))

                    if same(masked_crop, y):
                        matches.append(("index_masked", idx))
                        matches.append(("color_masked", comp["color"]))
                        if comp["area"] == max(c["area"] for c in comps):
                            matches.append(("largest_area_masked", None))
                        if comp["area"] == min(c["area"] for c in comps):
                            matches.append(("smallest_area_masked", None))
                        if comp["bbox_area"] == max(c["bbox_area"] for c in comps):
                            matches.append(("largest_bbox_masked", None))
                        if comp["bbox_area"] == min(c["bbox_area"] for c in comps):
                            matches.append(("smallest_bbox_masked", None))

                specs_for_all.append(set(matches))

            if not specs_for_all:
                continue

            common = set.intersection(*specs_for_all)
            for spec in common:
                selector_specs.append((bg, conn, spec))

    def select_component(x, bg, conn, spec):
        comps = connected_components(x, bg=bg, connectivity=conn)
        if not comps:
            return None

        kind, value = spec
        masked = "masked" in kind

        chosen = None

        if kind.startswith("index"):
            if value < 0 or value >= len(comps):
                return None
            chosen = comps[value]

        elif kind.startswith("color"):
            same_color = [c for c in comps if c["color"] == value]
            if len(same_color) != 1:
                return None
            chosen = same_color[0]

        elif kind.startswith("largest_area"):
            m = max(c["area"] for c in comps)
            arr = [c for c in comps if c["area"] == m]
            if len(arr) != 1:
                return None
            chosen = arr[0]

        elif kind.startswith("smallest_area"):
            m = min(c["area"] for c in comps)
            arr = [c for c in comps if c["area"] == m]
            if len(arr) != 1:
                return None
            chosen = arr[0]

        elif kind.startswith("largest_bbox"):
            m = max(c["bbox_area"] for c in comps)
            arr = [c for c in comps if c["bbox_area"] == m]
            if len(arr) != 1:
                return None
            chosen = arr[0]

        elif kind.startswith("smallest_bbox"):
            m = min(c["bbox_area"] for c in comps)
            arr = [c for c in comps if c["bbox_area"] == m]
            if len(arr) != 1:
                return None
            chosen = arr[0]

        if chosen is None:
            return None

        if masked:
            return component_crop_only(x, chosen, bg=bg)
        return chosen["crop"]

    for bg, conn, spec in selector_specs:
        def predictor(x, bg=bg, conn=conn, spec=spec):
            return select_component(x, bg, conn, spec)

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


def solver_panel_overlay(task):
    """
    Generalización de tu solver original:
    - detecta separadores por color o por líneas uniformes;
    - prueba varios fondos;
    - prueba varios órdenes;
    - prueba varios tipos de conflicto.
    """
    first_input = task.get("train", [{}])[0].get("input", [[0]])
    bg_cands = background_candidates(first_input)
    orders = ["normal", "reverse"]
    conflicts = ["last", "first", "max", "min"]

    # Cada variante de paneles puede depender de sep_color.
    sep_cands = [None] + separator_candidates(first_input)

    for sep_color, bg, order, conflict in product(sep_cands, bg_cands, orders, conflicts):

        def predictor(x, sep_color=sep_color, bg=bg, order=order, conflict=conflict):
            info = extract_panels(
                x,
                sep_color=sep_color,
                allow_all_uniform=(sep_color is None),
            )
            if info is None:
                return None

            panels = info["panels"]
            if len(panels) < 2:
                return None

            return overlay_panels(
                panels,
                bg=bg,
                order=order,
                conflict=conflict,
            )

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


def solver_panel_select(task):
    """
    Si el output es exactamente uno de los paneles.
    Aprende:
      - índice de panel;
      - panel con más no-bg;
      - panel con menos no-bg.
    """
    first_input = task.get("train", [{}])[0].get("input", [[0]])
    sep_cands = [None] + separator_candidates(first_input)
    bg_cands = background_candidates(first_input)

    specs = []

    for sep_color in sep_cands:
        train_specs = []

        for ex in task.get("train", []):
            x = as_np(ex["input"])
            y = as_np(ex["output"])
            info = extract_panels(
                x,
                sep_color=sep_color,
                allow_all_uniform=(sep_color is None),
            )
            if info is None:
                train_specs.append(set())
                continue

            panels = info["panels"]
            local = set()

            for idx, p in enumerate(panels):
                if same(p, y):
                    local.add(("index", idx))

            for bg in bg_cands:
                counts = [int(np.sum(p != bg)) for p in panels]
                if counts:
                    mx = max(counts)
                    mn = min(counts)

                    for idx, p in enumerate(panels):
                        if same(p, y) and counts[idx] == mx and counts.count(mx) == 1:
                            local.add(("max_non_bg", bg))
                        if same(p, y) and counts[idx] == mn and counts.count(mn) == 1:
                            local.add(("min_non_bg", bg))

            train_specs.append(local)

        if train_specs:
            common = set.intersection(*train_specs)
            for spec in common:
                specs.append((sep_color, spec))

    def choose_panel(x, sep_color, spec):
        info = extract_panels(
            x,
            sep_color=sep_color,
            allow_all_uniform=(sep_color is None),
        )
        if info is None:
            return None

        panels = info["panels"]
        kind, value = spec

        if kind == "index":
            idx = value
            if 0 <= idx < len(panels):
                return panels[idx]
            return None

        if kind in ("max_non_bg", "min_non_bg"):
            bg = value
            counts = [int(np.sum(p != bg)) for p in panels]
            target = max(counts) if kind == "max_non_bg" else min(counts)
            if counts.count(target) != 1:
                return None
            return panels[counts.index(target)]

        return None

    for sep_color, spec in specs:
        def predictor(x, sep_color=sep_color, spec=spec):
            return choose_panel(x, sep_color, spec)

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


def solver_panel_concat(task):
    """
    Si el output es la concatenación horizontal o vertical de paneles.
    """
    first_input = task.get("train", [{}])[0].get("input", [[0]])
    sep_cands = [None] + separator_candidates(first_input)
    directions = ["h", "v"]
    orders = ["normal", "reverse"]

    for sep_color, direction, order in product(sep_cands, directions, orders):

        def predictor(x, sep_color=sep_color, direction=direction, order=order):
            info = extract_panels(
                x,
                sep_color=sep_color,
                allow_all_uniform=(sep_color is None),
            )
            if info is None:
                return None

            panels = info["panels"]
            if len(panels) < 2:
                return None

            ps = panels if order == "normal" else list(reversed(panels))

            try:
                if direction == "h":
                    heights = [p.shape[0] for p in ps]
                    if len(set(heights)) != 1:
                        return None
                    return np.concatenate(ps, axis=1)
                else:
                    widths = [p.shape[1] for p in ps]
                    if len(set(widths)) != 1:
                        return None
                    return np.concatenate(ps, axis=0)
            except Exception:
                return None

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


def solver_trim_separator_lines(task):
    """
    Elimina filas/columnas separadoras uniformes.
    Útil cuando el output es la misma grilla sin líneas completas.
    """
    first_input = task.get("train", [{}])[0].get("input", [[0]])
    sep_cands = [None] + separator_candidates(first_input)

    for sep_color in sep_cands:

        def predictor(x, sep_color=sep_color):
            g = as_np(x)
            h, w = g.shape

            keep_rows = []
            keep_cols = []

            for r in range(h):
                c = uniform_line_color(g[r, :])
                if sep_color is None:
                    keep_rows.append(c is None)
                else:
                    keep_rows.append(c != sep_color)

            for cidx in range(w):
                c = uniform_line_color(g[:, cidx])
                if sep_color is None:
                    keep_cols.append(c is None)
                else:
                    keep_cols.append(c != sep_color)

            if not any(keep_rows) or not any(keep_cols):
                return None

            return g[np.ix_(keep_rows, keep_cols)]

        if validate_candidate(task, predictor):
            return predict_tests(task, predictor)

    return None


# ============================================================
# Solver principal
# ============================================================

SOLVERS = [
    solver_identity,
    solver_geometric,
    solver_color_map,
    solver_geom_plus_color_map,
    solver_crop_bbox,
    solver_upscale,
    solver_downscale_uniform,
    solver_component_selection,
    solver_trim_separator_lines,
    solver_panel_select,
    solver_panel_concat,
    solver_panel_overlay,
]


def solve_task(task, return_all=False):
    """
    Ejecuta todos los solvers. Cada solver se valida contra train.

    return_all=False:
        devuelve la primera predicción válida.

    return_all=True:
        devuelve lista de predicciones válidas únicas.
        Esto es útil si tu pipeline de Kaggle admite varios intentos.
    """
    valid_predictions = []

    for solver in SOLVERS:
        try:
            pred = solver(task)
        except Exception:
            pred = None

        if pred is not None:
            valid_predictions.append(pred)
            if not return_all:
                return pred

    valid_predictions = unique_predictions(valid_predictions)

    if return_all:
        return valid_predictions

    # Fallback seguro: identidad para cada test.
    # Si la tarea requiere otra forma, esto no ganará, pero evita crashear.
    fallback = []
    for ex in task.get("test", []):
        fallback.append(to_list(ex["input"]))
    return fallback


# Alias compatibles con distintos runners.
def solve(task):
    return solve_task(task)


def predict(task):
    return solve_task(task)


# Mantengo tu nombre original, pero ahora redirige al solver general.
def solve_grid_overlay_dynamic(task: dict):
    return solve_task(task)