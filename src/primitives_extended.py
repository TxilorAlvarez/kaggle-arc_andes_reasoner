"""
Compatibility shim for missing src.primitives_extended.

Goal: do NOT crash InductionEngine. Expose iterable registries as empty
containers and safe callable primitives when needed.
"""

from typing import Any, List, Dict

Grid = List[List[int]]

def identity(grid: Grid, *args, **kwargs) -> Grid:
    return grid

def noop(*args, **kwargs):
    return None

# Common iterable names that engines often expect.
EXTENDED_PRIMITIVES = []
PRIMITIVES_EXTENDED = []
ALL_PRIMITIVES = []
PRIMITIVES = []
EXTRA_PRIMITIVES = []
PRIMITIVE_LIST = []
EXTENDED_REGISTRY = {}
PRIMITIVE_REGISTRY = {}
REGISTRY = {}

def get_extended_primitives(*args, **kwargs) -> list:
    return []

def build_extended_primitives(*args, **kwargs) -> list:
    return []

def get_primitives(*args, **kwargs) -> list:
    return []

def primitive_registry(*args, **kwargs) -> dict:
    return {}

try:
    from src.primitives import *  # noqa
except Exception:
    pass

try:
    from src.dsl.primitives import *  # noqa
except Exception:
    pass

def __getattr__(name: str) -> Any:
    # Uppercase names are usually constants/registries: must be iterable-safe.
    if name.isupper():
        if "REGISTRY" in name or "MAP" in name or "DICT" in name:
            return {}
        return []

    # Builder/getter names should return iterable-safe empty containers.
    if name.startswith(("get_", "build_", "make_", "list_")):
        return lambda *args, **kwargs: []

    # Unknown primitive callable: identity is safer than crashing.
    return identity
