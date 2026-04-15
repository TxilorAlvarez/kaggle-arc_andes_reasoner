import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Apply transformation: Replace 8 with 7, and 1 with 0
        transformed_grid = np.where(input_grid == 8, 7, input_grid)
        transformed_grid = np.where(transformed_grid == 1, 0, transformed_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(transformed_grid, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        
        # Apply the same transformation logic
        result = np.where(input_grid == 8, 7, input_grid)
        result = np.where(result == 1, 0, result)
        
        predictions.append(result.tolist())
    
    return predictions