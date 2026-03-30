# src/near_miss_miner.py
"""
Fase 12: Near Miss Miner.

Objetivo:
analizar errores de predicción y convertirlos en señales útiles para
priorizar nuevas familias de solver y mejoras arquitectónicas.
"""

from typing import List, Dict, Any, Optional
from collections import Counter

from src.object_correspondence import analyze_object_correspondence, summarize_correspondence


Grid = List[List[int]]


def _shape(grid: Grid):
    return (len(grid), len(grid[0]))


def _same_shape(a: Grid, b: Grid) -> bool:
    return _shape(a) == _shape(b)


def _pixel_diff_count(a: Grid, b: Grid) -> Optional[int]:
    if not _same_shape(a, b):
        return None
    h, w = len(a), len(a[0])
    return sum(1 for r in range(h) for c in range(w) if a[r][c] != b[r][c])


def _pixel_diff_ratio(a: Grid, b: Grid) -> Optional[float]:
    diff = _pixel_diff_count(a, b)
    if diff is None:
        return None
    h, w = len(a), len(a[0])
    return diff / (h * w)


def _palette(grid: Grid) -> set:
    return set(v for row in grid for v in row)


def _nonzero_palette(grid: Grid) -> set:
    return set(v for row in grid for v in row if v != 0)


def _count_nonzero(grid: Grid) -> int:
    return sum(1 for row in grid for v in row if v != 0)


def _bbox_nonzero(grid: Grid):
    cells = [(r, c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c] != 0]
    if not cells:
        return None
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return (min(rs), min(cs), max(rs), max(cs))


def _bbox_shape(grid: Grid):
    bbox = _bbox_nonzero(grid)
    if bbox is None:
        return None
    r1, c1, r2, c2 = bbox
    return (r2 - r1 + 1, c2 - c1 + 1)


def classify_error(pred: Grid, truth: Grid) -> Dict[str, Any]:
    pred_shape = _shape(pred)
    truth_shape = _shape(truth)
    same_shape = pred_shape == truth_shape

    pixel_diff = _pixel_diff_count(pred, truth) if same_shape else None
    pixel_ratio = _pixel_diff_ratio(pred, truth) if same_shape else None

    pred_palette = _nonzero_palette(pred)
    truth_palette = _nonzero_palette(truth)

    same_palette = pred_palette == truth_palette
    same_nonzero = _count_nonzero(pred) == _count_nonzero(truth)
    same_bbox = _bbox_shape(pred) == _bbox_shape(truth)

    error_type = "unknown"

    if not same_shape:
        error_type = "size_mismatch"
    elif pixel_diff == 0:
        error_type = "exact"
    elif pixel_diff == 1:
        error_type = "single_pixel_error"
    elif same_shape and not same_palette and same_nonzero:
        error_type = "same_shape_wrong_color"
    elif same_shape and same_palette and not same_bbox:
        error_type = "same_shape_bbox_mismatch"
    elif same_shape and same_palette and pixel_ratio is not None and pixel_ratio <= 0.05:
        error_type = "near_miss_structure"
    elif same_shape and same_palette:
        error_type = "structure_or_position_error"
    else:
        error_type = "mixed_error"

    likely_family = suggest_family(error_type, pred, truth)

    return {
        "pred_shape": pred_shape,
        "truth_shape": truth_shape,
        "same_shape": same_shape,
        "pixel_diff": pixel_diff,
        "pixel_ratio": pixel_ratio,
        "same_palette": same_palette,
        "same_nonzero_count": same_nonzero,
        "same_bbox_shape": same_bbox,
        "error_type": error_type,
        "likely_family": likely_family,
    }


def suggest_family(error_type: str, pred: Grid, truth: Grid) -> str:
    if error_type == "single_pixel_error":
        return "outlier_or_denoise"
    if error_type == "same_shape_wrong_color":
        return "color_contextual"
    if error_type == "size_mismatch":
        return "extraction_or_expansion"
    if error_type == "same_shape_bbox_mismatch":
        return "object_relation"
    if error_type == "near_miss_structure":
        return "pattern_or_object_relation"
    if error_type == "structure_or_position_error":
        return "object_correspondence"
    return "unknown"


def analyze_prediction(pred: Grid, truth: Grid, include_correspondence: bool = True) -> Dict[str, Any]:
    """
    Análisis más completo de una predicción errónea.
    """
    base = classify_error(pred, truth)

    if include_correspondence and base["same_shape"]:
        corr = analyze_object_correspondence(pred, truth)
        base["object_correspondence"] = summarize_correspondence(corr)

    return base


def rank_near_misses(records: List[Dict[str, Any]], top_k: int = 20) -> List[Dict[str, Any]]:
    """
    Ordena registros por cercanía (menor diff primero).
    """
    def key_fn(x):
        ratio = x.get("pixel_ratio")
        same_shape = x.get("same_shape", False)
        if ratio is None:
            ratio = 999.0
        return (0 if same_shape else 1, ratio)

    return sorted(records, key=key_fn)[:top_k]


def aggregate_error_families(records: List[Dict[str, Any]]) -> Dict[str, int]:
    cnt = Counter(r.get("likely_family", "unknown") for r in records)
    return dict(cnt)