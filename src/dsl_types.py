# src/dsl_types.py
"""
Fase 12: Typed DSL foundations.

Objetivo:
definir tipos base y estructura de operaciones composables para una
DSL ligera orientada a ARC.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Callable, Any, Optional


# ============== TIPOS BASE ==============

@dataclass(frozen=True)
class DSLType:
    name: str


GRID = DSLType("Grid")
MASK = DSLType("Mask")
OBJECT = DSLType("Object")
OBJECTS = DSLType("Objects")
COLOR = DSLType("Color")
POINT = DSLType("Point")
BBOX = DSLType("BBox")
SCALAR = DSLType("Scalar")


# ============== REPRESENTACIÓN DE PROGRAMA ==============

@dataclass
class DSLValue:
    type: DSLType
    value: Any


@dataclass
class DSLOperation:
    name: str
    input_types: List[DSLType]
    output_type: DSLType
    fn: Optional[Callable] = None
    cost: int = 1
    tags: List[str] = field(default_factory=list)

    def signature(self) -> str:
        args = ", ".join(t.name for t in self.input_types)
        return f"{self.name}({args}) -> {self.output_type.name}"


@dataclass
class DSLProgram:
    operations: List[Tuple[DSLOperation, List[str]]]
    output_type: DSLType
    cost: int = 0

    def pretty(self) -> str:
        if not self.operations:
            return "<empty_program>"
        parts = []
        for op, args in self.operations:
            parts.append(f"{op.name}({', '.join(args)})")
        return " -> ".join(parts)


# ============== UTILIDADES DE TIPADO ==============

def types_match(expected: List[DSLType], actual: List[DSLType]) -> bool:
    if len(expected) != len(actual):
        return False
    return all(e.name == a.name for e, a in zip(expected, actual))


def can_compose(op1: DSLOperation, op2: DSLOperation) -> bool:
    """
    Verdadero si la salida de op1 puede alimentar la entrada principal de op2.
    Versión simple: exige que op2 reciba al menos un argumento y que el primero
    coincida con la salida de op1.
    """
    if not op2.input_types:
        return False
    return op1.output_type.name == op2.input_types[0].name


def op_cost(program_ops: List[DSLOperation]) -> int:
    return sum(op.cost for op in program_ops)


def filter_ops_by_input_type(ops: List[DSLOperation], input_type: DSLType) -> List[DSLOperation]:
    return [op for op in ops if op.input_types and op.input_types[0].name == input_type.name]


def filter_ops_by_output_type(ops: List[DSLOperation], output_type: DSLType) -> List[DSLOperation]:
    return [op for op in ops if op.output_type.name == output_type.name]