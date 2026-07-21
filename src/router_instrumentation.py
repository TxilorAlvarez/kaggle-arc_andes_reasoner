"""
src/router_instrumentation.py

Instrumentación para auditar y logguear decisiones del router.

Objetivo: Registrar qué solvers fueron considerados, por qué fueron filtrados o seleccionados,
para poder auditar la precisión del routing sin modificar la lógica principal.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime


class RouterInstrument:
    """Tracks router decisions for debugging and analysis."""
    
    def __init__(self, output_path: str = "artifacts/router_decisions.json"):
        self.output_path = output_path
        self.decisions: List[Dict[str, Any]] = []
    
    def record_task_start(self, task_id: str, family: str, candidate_solvers: List[str]):
        """Record when we start routing a task."""
        self.current_decision = {
            "task_id": task_id,
            "timestamp": datetime.now().isoformat(),
            "family": family,
            "candidate_solvers": candidate_solvers,
            "solver_evaluations": [],
            "final_selection": None,
        }
    
    def record_solver_evaluation(
        self,
        solver_name: str,
        passed_precondition: bool,
        precondition_reason: str = "",
        score: float = 0.0,
        selected: bool = False,
    ):
        """Record evaluation of a single solver."""
        if not hasattr(self, "current_decision"):
            return
        
        evaluation = {
            "solver_name": solver_name,
            "passed_precondition": passed_precondition,
            "precondition_reason": precondition_reason,
            "score": score,
            "selected": selected,
        }
        self.current_decision["solver_evaluations"].append(evaluation)
    
    def record_task_end(self, selected_solver: Optional[str] = None):
        """Record when we finish routing a task."""
        if not hasattr(self, "current_decision"):
            return
        
        self.current_decision["final_selection"] = selected_solver
        self.decisions.append(self.current_decision)
        delattr(self, "current_decision")
    
    def save(self):
        """Save decisions to file."""
        os.makedirs(os.path.dirname(self.output_path) or ".", exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_tasks": len(self.decisions),
                    "decisions": self.decisions,
                    "summary": self._compute_summary(),
                },
                f,
                indent=2,
            )
    
    def _compute_summary(self) -> Dict[str, Any]:
        """Compute summary statistics."""
        precondition_failures = 0
        solvers_with_precondition_failures = {}
        families = {}
        
        for decision in self.decisions:
            family = decision.get("family")
            if family not in families:
                families[family] = 0
            families[family] += 1
            
            for eval_result in decision.get("solver_evaluations", []):
                solver = eval_result.get("solver_name")
                if not eval_result.get("passed_precondition"):
                    precondition_failures += 1
                    if solver not in solvers_with_precondition_failures:
                        solvers_with_precondition_failures[solver] = 0
                    solvers_with_precondition_failures[solver] += 1
        
        return {
            "total_precondition_failures": precondition_failures,
            "solvers_with_precondition_failures": solvers_with_precondition_failures,
            "families": families,
        }


# Global instrument instance
_router_instrument: Optional[RouterInstrument] = None


def get_router_instrument() -> RouterInstrument:
    """Get or create the global router instrument."""
    global _router_instrument
    if _router_instrument is None:
        _router_instrument = RouterInstrument()
    return _router_instrument


def initialize_router_instrument(output_path: str = "artifacts/router_decisions.json"):
    """Initialize the router instrument with custom output path."""
    global _router_instrument
    _router_instrument = RouterInstrument(output_path=output_path)
    return _router_instrument
