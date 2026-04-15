import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Extract the first 6 rows and replace 2 with 8
        transformed_grid = np.where(input_grid[:6] == 2, 8, input_grid[:6])
        
        # Validate against expected output
        if not np.array_equal(transformed_grid, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        # Apply the same transformation logic
        result = np.where(input_grid[:6] == 2, 8, input_grid[:6])
        predictions.append(result.tolist())
    
    return predictions