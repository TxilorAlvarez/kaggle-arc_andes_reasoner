"""
marker_extract.py — Solver for tasks where a marker pixel (singleton color)
indicates which nearby object/cluster to extract as output.
Handles both connected and disconnected pixel groups.
"""
import numpy as np
from collections import defaultdict


def _flood_fill(grid, r, c, visited):
    color = grid[r, c]
    comp = []
    stack = [(r, c)]
    visited[r, c] = True
    while stack:
        cr, cc = stack.pop()
        comp.append((cr, cc))
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]:
                if not visited[nr, nc] and grid[nr, nc] == color:
                    visited[nr, nc] = True
                    stack.append((nr, nc))
    return comp


def _get_all_objects(grid):
    visited = np.zeros(grid.shape, dtype=bool)
    objects = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if grid[r, c] != 0 and not visited[r, c]:
                color = int(grid[r, c])
                comp = _flood_fill(grid, r, c, visited)
                objects.append((color, comp))
    return objects


def _bbox(comp):
    rows = [r for r, c in comp]
    cols = [c for r, c in comp]
    return min(rows), min(cols), max(rows), max(cols)


def _extract_normalized(comp, main_color):
    min_r, min_c, max_r, max_c = _bbox(comp)
    h = max_r - min_r + 1
    w = max_c - min_c + 1
    out = np.zeros((h, w), dtype=int)
    for r, c in comp:
        out[r - min_r, c - min_c] = main_color
    return out


def _min_distance_point(marker_pos, comp):
    mr, mc = marker_pos
    return min(abs(r - mr) + abs(c - mc) for r, c in comp)


def _cluster_components(components, marker_pos, output_shape):
    """
    Try all possible clusters of components that fit the expected output shape.
    A cluster is valid if its bounding box matches output_shape.
    Among valid clusters, pick the one closest to marker.
    """
    if not components:
        return None

    out_h, out_w = output_shape
    best_cluster = None
    best_dist = float('inf')

    # Try each component as seed, then greedily add nearby ones
    # that fit within the expected bbox size
    for seed_idx in range(len(components)):
        seed = components[seed_idx]
        seed_bb = _bbox(seed)

        # Try to find a bbox of size out_h x out_w that contains the seed
        # and is closest to marker
        min_r_seed, min_c_seed, max_r_seed, max_c_seed = seed_bb

        # The top-left of the bbox can range
        for top_r in range(max_r_seed - out_h + 1, min_r_seed + 1):
            for top_c in range(max_c_seed - out_w + 1, min_c_seed + 1):
                bot_r = top_r + out_h - 1
                bot_c = top_c + out_w - 1

                # Collect all pixels of main_color in this bbox
                cluster = []
                for comp in components:
                    for r, c in comp:
                        if top_r <= r <= bot_r and top_c <= c <= bot_c:
                            cluster.append((r, c))

                if not cluster:
                    continue

                # Check that the cluster bbox matches output_shape exactly
                cl_bb = _bbox(cluster)
                cl_h = cl_bb[2] - cl_bb[0] + 1
                cl_w = cl_bb[3] - cl_bb[1] + 1
                if cl_h != out_h or cl_w != out_w:
                    continue

                mr, mc = marker_pos
                dist = min(abs(r - mr) + abs(c - mc) for r, c in cluster)

                if dist < best_dist:
                    best_dist = dist
                    best_cluster = cluster

    return best_cluster


def _find_marker_and_objects(grid):
    objs = _get_all_objects(grid)
    if not objs:
        return None

    color_pixels = defaultdict(int)
    color_components = defaultdict(list)
    for color, comp in objs:
        color_pixels[color] += len(comp)
        color_components[color].append(comp)

    marker_color = None
    marker_pos = None

    for color, total_px in color_pixels.items():
        if total_px == 1:
            if marker_color is not None:
                return None
            marker_color = color
            marker_pos = color_components[color][0][0]

    if marker_color is None:
        return None

    other_colors = [c for c in color_pixels if c != marker_color]
    if len(other_colors) != 1:
        return None
    main_color = other_colors[0]

    main_components = color_components[main_color]
    return marker_color, marker_pos, main_color, main_components


def solve_marker_extract(task):
    """
    Strategy 1: Closest connected component to marker
    Strategy 2: Cluster of components near marker matching output bbox size
    """
    train = task['train']
    test = task['test']

    # First, determine output shape from training (should be consistent)
    output_shapes = set()
    for ex in train:
        out = np.array(ex['output'])
        output_shapes.add(out.shape)

    if len(output_shapes) != 1:
        return None
    expected_shape = output_shapes.pop()

    # === Strategy 1: Simple closest component ===
    train_preds_s1 = []
    s1_ok = True
    for ex in train:
        in_grid = np.array(ex['input'])
        info = _find_marker_and_objects(in_grid)
        if info is None:
            s1_ok = False
            break

        marker_color, marker_pos, main_color, components = info
        if len(components) < 2:
            s1_ok = False
            break

        dists = [(i, _min_distance_point(marker_pos, comp)) for i, comp in enumerate(components)]
        dists.sort(key=lambda x: x[1])
        closest = components[dists[0][0]]
        pred = _extract_normalized(closest, main_color)

        if pred.shape != expected_shape:
            s1_ok = False
            break

        expected_out = np.array(ex['output'])
        if not np.array_equal(pred, expected_out):
            s1_ok = False
            break

        train_preds_s1.append(pred.tolist())

    if s1_ok:
        test_predictions = []
        for tex in test:
            in_grid = np.array(tex['input'])
            info = _find_marker_and_objects(in_grid)
            if info is None:
                return None
            marker_color, marker_pos, main_color, components = info
            dists = [(i, _min_distance_point(marker_pos, comp)) for i, comp in enumerate(components)]
            dists.sort(key=lambda x: x[1])
            closest = components[dists[0][0]]
            pred = _extract_normalized(closest, main_color)
            test_predictions.append(pred.tolist())

        return {
            'train_predictions': train_preds_s1,
            'test_predictions': test_predictions,
            'engine_mode': 'marker_extract_closest',
        }

    # === Strategy 2: Cluster matching output shape ===
    train_preds_s2 = []
    s2_ok = True
    for ex in train:
        in_grid = np.array(ex['input'])
        info = _find_marker_and_objects(in_grid)
        if info is None:
            s2_ok = False
            break

        marker_color, marker_pos, main_color, components = info
        cluster = _cluster_components(components, marker_pos, expected_shape)
        if cluster is None:
            s2_ok = False
            break

        pred = _extract_normalized(cluster, main_color)
        expected_out = np.array(ex['output'])
        if not np.array_equal(pred, expected_out):
            s2_ok = False
            break

        train_preds_s2.append(pred.tolist())

    if s2_ok:
        test_predictions = []
        for tex in test:
            in_grid = np.array(tex['input'])
            info = _find_marker_and_objects(in_grid)
            if info is None:
                return None
            marker_color, marker_pos, main_color, components = info
            cluster = _cluster_components(components, marker_pos, expected_shape)
            if cluster is None:
                return None
            pred = _extract_normalized(cluster, main_color)
            test_predictions.append(pred.tolist())

        return {
            'train_predictions': train_preds_s2,
            'test_predictions': test_predictions,
            'engine_mode': 'marker_extract_cluster',
        }

    return None
