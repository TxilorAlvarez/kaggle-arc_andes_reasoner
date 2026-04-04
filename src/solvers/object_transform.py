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