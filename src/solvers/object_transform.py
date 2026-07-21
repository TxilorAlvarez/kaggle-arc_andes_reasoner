from src.io import Grid
from src.grid_ops import grid_to_list
from src.objects import find_objects


def _as_grid(g):
    return Grid(grid=g) if not isinstance(g, Grid) else g


def _make_zero_grid(h, w):
    return [[0 for _ in range(w)] for _ in range(h)]


def _bbox_hw(bbox):
    r1, c1, r2, c2 = bbox
    return (r2 - r1 + 1), (c2 - c1 + 1)


def _top_left(obj):
    r1, c1, _, _ = obj["bbox"]
    return r1, c1


def _crop_object_from_grid(g, obj, color=None):
    min_r, min_c, max_r, max_c = obj["bbox"]
    out = []
    pixels = set(obj["pixels"])
    paint_color = obj["color"] if color is None else color

    for r in range(min_r, max_r + 1):
        row = []
        for c in range(min_c, max_c + 1):
            if (r, c) in pixels:
                row.append(paint_color)
            else:
                row.append(0)
        out.append(row)

    return out


def _paint_object_same_canvas(g, obj, color=None):
    h, w = len(g), len(g[0])
    out = _make_zero_grid(h, w)
    paint_color = obj["color"] if color is None else color
    for r, c in obj["pixels"]:
        out[r][c] = paint_color
    return out


def _paint_object_normalized(obj, color=None):
    min_r, min_c, max_r, max_c = obj["bbox"]
    h = max_r - min_r + 1
    w = max_c - min_c + 1
    out = _make_zero_grid(h, w)
    paint_color = obj["color"] if color is None else color
    for r, c in obj["pixels"]:
        out[r - min_r][c - min_c] = paint_color
    return out


def _sort_key_largest(obj):
    return (
        len(obj["pixels"]),
        obj["bbox"][2] - obj["bbox"][0] + 1,
        obj["bbox"][3] - obj["bbox"][1] + 1,
        -obj["bbox"][0],
        -obj["bbox"][1],
    )


def _sort_key_smallest(obj):
    return (
        len(obj["pixels"]),
        obj["bbox"][2] - obj["bbox"][0] + 1,
        obj["bbox"][3] - obj["bbox"][1] + 1,
        obj["bbox"][0],
        obj["bbox"][1],
    )


def _select_largest(objs):
    if not objs:
        return None
    return max(objs, key=_sort_key_largest)


def _select_smallest(objs):
    if not objs:
        return None
    return min(objs, key=_sort_key_smallest)


def _select_topmost(objs):
    if not objs:
        return None
    return min(
        objs,
        key=lambda o: (o["bbox"][0], o["bbox"][1], -len(o["pixels"]))
    )


def _select_leftmost(objs):
    if not objs:
        return None
    return min(
        objs,
        key=lambda o: (o["bbox"][1], o["bbox"][0], -len(o["pixels"]))
    )


def _select_rightmost(objs):
    if not objs:
        return None
    return max(
        objs,
        key=lambda o: (o["bbox"][1], -o["bbox"][0], len(o["pixels"]))
    )


def _select_bottommost(objs):
    if not objs:
        return None
    return max(
        objs,
        key=lambda o: (o["bbox"][0], -o["bbox"][1], len(o["pixels"]))
    )


def _select_unique_color(objs):
    if not objs:
        return None

    freq = {}
    for o in objs:
        freq[o["color"]] = freq.get(o["color"], 0) + 1

    uniq = [o for o in objs if freq[o["color"]] == 1]
    if len(uniq) != 1:
        return None
    return uniq[0]


def _select_by_rank(objs, rank=0, reverse=True):
    if not objs:
        return None
    ranked = sorted(
        objs,
        key=lambda o: (
            len(o["pixels"]),
            _bbox_hw(o["bbox"])[0],
            _bbox_hw(o["bbox"])[1],
            -o["bbox"][0],
            -o["bbox"][1],
        ),
        reverse=reverse,
    )
    if 0 <= rank < len(ranked):
        return ranked[rank]
    return None


def _extract_selected_object(
    grid: Grid,
    selector_fn,
    output_mode: str = "cropped_bbox",
    recolor: int = None,
):
    g = grid_to_list(grid)
    objs = find_objects(grid, bg_color=0)

    if not objs:
        return _as_grid(g)

    selected = selector_fn(objs)
    if selected is None:
        return _as_grid(g)

    if output_mode == "cropped_bbox":
        return _as_grid(_crop_object_from_grid(g, selected, color=recolor))

    if output_mode == "same_canvas":
        return _as_grid(_paint_object_same_canvas(g, selected, color=recolor))

    if output_mode == "normalized_shape":
        return _as_grid(_paint_object_normalized(selected, color=recolor))

    return _as_grid(g)


def solve_largest_object(grid: Grid) -> Grid:
    """
    Extrae el objeto más grande en su bounding box.
    """
    return _extract_selected_object(
        grid,
        selector_fn=_select_largest,
        output_mode="cropped_bbox",
    )


def solve_smallest_object(grid: Grid) -> Grid:
    """
    Extrae el objeto más pequeño en su bounding box.
    """
    return _extract_selected_object(
        grid,
        selector_fn=_select_smallest,
        output_mode="cropped_bbox",
    )


def solve_topmost_object(grid: Grid) -> Grid:
    """
    Extrae el objeto más arriba.
    """
    return _extract_selected_object(
        grid,
        selector_fn=_select_topmost,
        output_mode="cropped_bbox",
    )


def solve_leftmost_object(grid: Grid) -> Grid:
    """
    Extrae el objeto más a la izquierda.
    """
    return _extract_selected_object(
        grid,
        selector_fn=_select_leftmost,
        output_mode="cropped_bbox",
    )


def solve_rightmost_object(grid: Grid) -> Grid:
    """
    Extrae el objeto más a la derecha.
    """
    return _extract_selected_object(
        grid,
        selector_fn=_select_rightmost,
        output_mode="cropped_bbox",
    )


def solve_bottommost_object(grid: Grid) -> Grid:
    """
    Extrae el objeto más abajo.
    """
    return _extract_selected_object(
        grid,
        selector_fn=_select_bottommost,
        output_mode="cropped_bbox",
    )


def solve_unique_color_object(grid: Grid) -> Grid:
    """
    Extrae el único objeto cuyo color aparece una sola vez.
    """
    return _extract_selected_object(
        grid,
        selector_fn=_select_unique_color,
        output_mode="cropped_bbox",
    )


def solve_largest_object_same_canvas(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_largest,
        output_mode="same_canvas",
    )


def solve_smallest_object_same_canvas(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_smallest,
        output_mode="same_canvas",
    )


def solve_unique_color_object_same_canvas(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_unique_color,
        output_mode="same_canvas",
    )


def solve_largest_object_normalized(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_largest,
        output_mode="normalized_shape",
    )


def solve_smallest_object_normalized(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_smallest,
        output_mode="normalized_shape",
    )


def solve_second_largest_object(grid: Grid) -> Grid:
    g = grid_to_list(grid)
    objs = find_objects(grid, bg_color=0)
    if len(objs) < 2:
        return _as_grid(g)

    selected = _select_by_rank(objs, rank=1, reverse=True)
    if selected is None:
        return _as_grid(g)

    return _as_grid(_crop_object_from_grid(g, selected))


def solve_second_smallest_object(grid: Grid) -> Grid:
    g = grid_to_list(grid)
    objs = find_objects(grid, bg_color=0)
    if len(objs) < 2:
        return _as_grid(g)

    ranked = sorted(
        objs,
        key=lambda o: (
            len(o["pixels"]),
            _bbox_hw(o["bbox"])[0],
            _bbox_hw(o["bbox"])[1],
            o["bbox"][0],
            o["bbox"][1],
        )
    )
    selected = ranked[1]
    return _as_grid(_crop_object_from_grid(g, selected))


def solve_largest_object_recolor_1(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_largest,
        output_mode="cropped_bbox",
        recolor=1,
    )


def solve_largest_object_recolor_2(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_largest,
        output_mode="cropped_bbox",
        recolor=2,
    )


def solve_unique_color_object_recolor_1(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_unique_color,
        output_mode="cropped_bbox",
        recolor=1,
    )


def solve_unique_color_object_recolor_2(grid: Grid) -> Grid:
    return _extract_selected_object(
        grid,
        selector_fn=_select_unique_color,
        output_mode="cropped_bbox",
        recolor=2,
    )

# ============================================================
# PROGRAM SYNTHESIS
# ============================================================

def solve_program_synthesis(task):
    """
    Sintetiza un programa combinando transformaciones básicas.
    Prueba transformaciones individuales y composiciones de profundidad 2.
    """
    import numpy as np

    train = task.get("train", [])
    test = task.get("test", [])
    if not train or not test:
        return None

    def _grid_to_raw(grid):
        if grid is None:
            return None

        if hasattr(grid, "grid"):
            grid = grid.grid

        if hasattr(grid, "tolist"):
            try:
                grid = grid.tolist()
            except Exception:
                pass

        if isinstance(grid, dict):
            for key in ("input", "output", "grid"):
                if key in grid:
                    return _grid_to_raw(grid[key])
            return None

        if isinstance(grid, (list, tuple)):
            try:
                return [[int(c) for c in row] for row in grid]
            except Exception:
                return None

        return None

    def _to_np(grid):
        raw = _grid_to_raw(grid)
        if raw is None:
            return None
        try:
            return np.array(raw, dtype=int)
        except Exception:
            return None

    def _from_np(arr):
        if arr is None:
            return None
        try:
            return arr.tolist()
        except Exception:
            return None

    def _match(a, b):
        if a is None or b is None:
            return False
        try:
            return np.array_equal(a, b)
        except Exception:
            return False

    # ── Transformaciones primitivas ──────────────────────
    def t_rot90(g):
        return np.rot90(g, 1)

    def t_rot180(g):
        return np.rot90(g, 2)

    def t_rot270(g):
        return np.rot90(g, 3)

    def t_fliph(g):
        return np.fliplr(g)

    def t_flipv(g):
        return np.flipud(g)

    def t_transpose(g):
        return g.T

    def t_crop_nonzero(g):
        rows = np.any(g != 0, axis=1)
        cols = np.any(g != 0, axis=0)
        if not rows.any() or not cols.any():
            return g
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        return g[rmin:rmax + 1, cmin:cmax + 1]

    def t_remove_bg(g):
        vals, counts = np.unique(g, return_counts=True)
        bg = vals[np.argmax(counts)]
        mask = g != bg
        if not mask.any():
            return g
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any() or not cols.any():
            return g
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        return g[rmin:rmax + 1, cmin:cmax + 1]

    def t_remove_empty_rows(g):
        mask = np.any(g != 0, axis=1)
        if not mask.any():
            return g
        return g[mask]

    def t_remove_empty_cols(g):
        mask = np.any(g != 0, axis=0)
        if not mask.any():
            return g
        return g[:, mask]

    def t_remove_empty_both(g):
        return t_remove_empty_cols(t_remove_empty_rows(g))

    def t_extract_interior(g):
        if g.shape[0] < 3 or g.shape[1] < 3:
            return g
        return g[1:-1, 1:-1]

    def t_replace_bg_with_zero(g):
        vals, counts = np.unique(g, return_counts=True)
        bg = vals[np.argmax(counts)]
        if bg == 0:
            return g
        result = g.copy()
        result[result == bg] = 0
        return result

    transforms = [
        ("rot90", t_rot90),
        ("rot180", t_rot180),
        ("rot270", t_rot270),
        ("fliph", t_fliph),
        ("flipv", t_flipv),
        ("transpose", t_transpose),
        ("crop_nz", t_crop_nonzero),
        ("rm_bg", t_remove_bg),
        ("rm_empty_rows", t_remove_empty_rows),
        ("rm_empty_cols", t_remove_empty_cols),
        ("rm_empty_both", t_remove_empty_both),
        ("interior", t_extract_interior),
        ("bg_to_zero", t_replace_bg_with_zero),
    ]

    # ── Validar programa contra todos los train ──────────
    def _try_program(fns):
        for pair in train:
            inp = _to_np(pair.get("input"))
            out = _to_np(pair.get("output"))
            if inp is None or out is None:
                return False
            try:
                result = inp.copy()
                for fn in fns:
                    result = fn(result)
                if not _match(result, out):
                    return False
            except Exception:
                return False
        return True

    def _apply_program(fns):
        train_preds = []
        test_preds = []

        for pair in train:
            inp = _to_np(pair.get("input"))
            if inp is None:
                return None, None
            try:
                result = inp.copy()
                for fn in fns:
                    result = fn(result)
                train_preds.append(_from_np(result))
            except Exception:
                return None, None

        for pair in test:
            inp = _to_np(pair.get("input"))
            if inp is None:
                return None, None
            try:
                result = inp.copy()
                for fn in fns:
                    result = fn(result)
                test_preds.append(_from_np(result))
            except Exception:
                return None, None

        return train_preds, test_preds

    # ── Depth 1: transformaciones individuales ───────────
    for name, fn in transforms:
        try:
            if _try_program([fn]):
                train_preds, test_preds = _apply_program([fn])
                if train_preds and test_preds and len(test_preds) == len(test):
                    return {
                        "train_predictions": train_preds,
                        "test_predictions": test_preds,
                        "program": [name],
                    }
        except Exception:
            continue

    # ── Depth 2: composiciones de 2 transforms ───────────
    for name1, fn1 in transforms:
        for name2, fn2 in transforms:
            if name1 == name2:
                continue
            try:
                if _try_program([fn2, fn1]):
                    train_preds, test_preds = _apply_program([fn2, fn1])
                    if train_preds and test_preds and len(test_preds) == len(test):
                        return {
                            "train_predictions": train_preds,
                            "test_predictions": test_preds,
                            "program": [name2, name1],
                        }
            except Exception:
                continue

    return None