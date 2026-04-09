"""
src/synthesis/synthesizer.py

Program Synthesizer BFS guiado por perfil.
"""

from typing import Dict, Any, Optional, List
from collections import deque
import hashlib
import json

from src.synthesis.program_state import ProgramState
from src.synthesis.search_space import allowed_operations


def _hash_grid(grid) -> str:
    try:
        return hashlib.md5(
            json.dumps(grid, separators=(",", ":")).encode()
        ).hexdigest()
    except Exception:
        return "invalid"


def _apply_program(program_ops, grid):
    current = grid

    for op in program_ops:
        try:
            current = op.fn(current)
        except Exception:
            return None

        if current is None:
            return None

    return current


def _validates_on_train(program_ops, train_pairs):
    for pair in train_pairs:
        pred = _apply_program(program_ops, pair["input"])
        if pred is None or pred != pair["output"]:
            return False
    return True


def synthesize_program(
    task: Dict[str, Any],
    profile: Dict[str, Any],
    max_depth: int = 3,
    max_nodes: int = 5000,
) -> Optional[Dict[str, Any]]:

    train_pairs = task.get("train", [])
    test_pairs = task.get("test", [])

    if not train_pairs:
        return None

    operations = allowed_operations(profile)

    queue = deque()
    visited_hashes = set()
    nodes_expanded = 0

    # Inicialización depth 1
    for op in operations:
        try:
            first_pred = op.fn(train_pairs[0]["input"])
        except Exception:
            continue

        if first_pred is None:
            continue

        h = _hash_grid(first_pred)
        state = ProgramState(
            operations=[op],
            op_names=[op.name],
            depth=1,
            state_hash=h,
        )
        queue.append(state)
        visited_hashes.add(h)

    # BFS
    while queue and nodes_expanded < max_nodes:
        state = queue.popleft()
        nodes_expanded += 1

        # Validación completa
        if _validates_on_train(state.operations, train_pairs):

            # Aplicar a test
            test_predictions = []
            for pair in test_pairs:
                pred = _apply_program(state.operations, pair["input"])
                if pred is None:
                    return None
                test_predictions.append(pred)

            train_predictions = []
            for pair in train_pairs:
                train_predictions.append(
                    _apply_program(state.operations, pair["input"])
                )

            return {
                "train_predictions": train_predictions,
                "test_predictions": test_predictions,
                "program_name": state.program_name(),
            }

        # Expandir si no alcanzó max depth
        if state.depth >= max_depth:
            continue

        for op in operations:
            new_ops = state.operations + [op]

            try:
                pred = _apply_program(new_ops, train_pairs[0]["input"])
            except Exception:
                continue

            if pred is None:
                continue

            h = _hash_grid(pred)
            if h in visited_hashes:
                continue

            visited_hashes.add(h)

            new_state = state.extend(op, op.name, h)
            queue.append(new_state)

    return None