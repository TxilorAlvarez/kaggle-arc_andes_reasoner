"""
src/synthesis/program_state.py

Representa un estado parcial del programa durante síntesis.
"""

from typing import List, Dict, Any, Callable


class ProgramState:
    """
    Representa:
        - Lista de operaciones
        - Profundidad
        - Hash del estado intermedio (para deduplicación)
    """

    def __init__(
        self,
        operations: List[Callable],
        op_names: List[str],
        depth: int,
        state_hash: str,
    ):
        self.operations = operations
        self.op_names = op_names
        self.depth = depth
        self.state_hash = state_hash

    def extend(self, op_fn: Callable, op_name: str, new_hash: str):
        return ProgramState(
            operations=self.operations + [op_fn],
            op_names=self.op_names + [op_name],
            depth=self.depth + 1,
            state_hash=new_hash,
        )

    def program_name(self) -> str:
        return " -> ".join(self.op_names)