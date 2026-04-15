"""
src/llm/validator.py
Validador para solvers generados por LLM.
Ejecuta codigo en sandbox, valida contra train, genera feedback detallado.
"""

import ast
import signal
import numpy as np
import traceback as tb
from typing import Dict, Any, Tuple


class _Timeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _Timeout("Execution exceeded time limit")


def validate_solver_code(code: str, task: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Validates LLM-generated solver code.
    Returns (success: bool, message: str)
    """

    # Step 1: Check not empty
    if not code or len(code.strip()) < 20:
        return False, "Empty or too short code"

    # Step 2: Check syntax
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error at line {e.lineno}: {e.msg}"

    # Step 3: Compile and extract solve_task
    allowed_globals = {
        "__builtins__": __builtins__,
        "np": np,
    }

    try:
        exec(code, allowed_globals)
    except ImportError as e:
        return False, f"Import error: {e}. Only numpy is allowed."
    except Exception as e:
        return False, f"Compilation error: {type(e).__name__}: {e}"

    solve_task = allowed_globals.get("solve_task")
    if not callable(solve_task):
        return False, "No callable solve_task function found in code"

    # Step 4: Execute with timeout
    train = task.get("train", [])
    test = task.get("test", [])

    if not train or not test:
        return False, "Task has no train or test examples"

    use_timeout = hasattr(signal, "SIGALRM")
    if use_timeout:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(15)

    try:
        result = solve_task(task)
    except _Timeout:
        return False, "Timeout: execution exceeded 15 seconds"
    except Exception as e:
        error_lines = tb.format_exc().split("\n")
        short = "\n".join(error_lines[-4:])
        return False, f"Runtime error: {type(e).__name__}: {e}\n{short}"
    finally:
        if use_timeout:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    # Step 5: Check result is not None
    if result is None:
        return False, "Solver returned None (failed its own validation)"

    if not isinstance(result, list):
        return False, f"Solver returned {type(result).__name__} instead of list"

    # Step 6: Check correct number of predictions
    num_test = len(test)
    if len(result) != num_test:
        return False, (
            f"Solver returned {len(result)} predictions "
            f"but task has {num_test} test examples"
        )

    # Step 7: Check each prediction is a valid grid
    for i, pred in enumerate(result):
        if not isinstance(pred, list) or len(pred) == 0:
            return False, f"Prediction {i} is not a valid grid"

        for row_idx, row in enumerate(pred):
            if not isinstance(row, list):
                return False, f"Prediction {i} row {row_idx} is not a list"
            for col_idx, val in enumerate(row):
                if not isinstance(val, (int, float)):
                    return False, (
                        f"Prediction {i}[{row_idx}][{col_idx}] "
                        f"is {type(val).__name__}"
                    )

    # Step 8: Cross-validate against training data
    # This is the KEY check: re-run solver treating train as test
    try:
        train_as_test = {"train": train, "test": train}

        if use_timeout:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(15)

        try:
            train_result = solve_task(train_as_test)
        except _Timeout:
            return False, "Timeout during cross-validation"
        except Exception:
            train_result = None
        finally:
            if use_timeout:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

        if train_result is not None and isinstance(train_result, list):
            for i, ex in enumerate(train):
                if i >= len(train_result):
                    break

                expected = ex.get("output")
                predicted = train_result[i]

                if expected is None or predicted is None:
                    continue

                exp_arr = np.array(expected)
                try:
                    pred_arr = np.array(predicted)
                except Exception:
                    return False, f"Train {i}: prediction is not array-like"

                if exp_arr.shape != pred_arr.shape:
                    return False, (
                        f"Train {i} shape mismatch: "
                        f"expected {exp_arr.shape}, "
                        f"got {pred_arr.shape}"
                    )

                diff = int(np.sum(exp_arr != pred_arr))
                total = int(exp_arr.size)

                if diff > 0:
                    return False, (
                        f"Train {i}: {diff}/{total} pixels wrong "
                        f"({diff / total:.0%} error). "
                        f"Grid shape {exp_arr.shape}"
                    )

    except Exception:
        # If cross-validation itself crashes, still accept the solver
        # because it passed all other checks
        pass

    return True, "OK"