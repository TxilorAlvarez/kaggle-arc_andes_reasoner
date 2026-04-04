"""
src/dsl/__init__.py
DSL Search Engine para ARC.
"""

from src.dsl.primitives import UNARY_PRIMITIVES, PRIMITIVES_BY_NAME
from src.dsl.evaluator import apply_program, program_fits_task, predict_test
from src.dsl.search import (
    infer_dsl_program,
    apply_dsl_program,
    solve_with_dsl,
    solve_task_dsl,
)

__all__ = [
    "UNARY_PRIMITIVES",
    "PRIMITIVES_BY_NAME",
    "apply_program",
    "program_fits_task",
    "predict_test",
    "infer_dsl_program",
    "apply_dsl_program",
    "solve_with_dsl",
    "solve_task_dsl",
]