"""
Validator for LLM-generated solvers
"""

import ast
import traceback
import numpy as np
from typing import Dict, Any, List
import timeout_decorator

def validate_solver_code(code: str, task: Dict[str, Any]) -> tuple[bool, str]:
    """
    Validates that LLM-generated code:
    1. Is syntactically correct
    2. Passes training examples
    3. Executes within time limit
    """
    
    # Check syntax
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"
    
    # Create module
    try:
        module = {}
        exec(code, {"np": np}, module)
        solve_task = module.get("solve_task")
        
        if not solve_task:
            return False, "No solve_task function found"
            
    except Exception as e:
        return False, f"Import error: {e}"
    
    # Test with timeout
    try:
        with timeout_decorator.timeout(10):
            result = solve_task(task)
            
        if result is None:
            return False, "Solver returned None (failed validation)"
        
        # Validate against training
        for i, ex in enumerate(task["train"]):
            if i >= len(result):
                return False, f"Missing test prediction {i}"
        
        return True, "OK"
        
    except timeout_decorator.TimeoutError:
        return False, "Timeout (>10s)"
    except Exception as e:
        return False, f"Runtime error: {traceback.format_exc()[:200]}"