import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        # Convert input grid to numpy array for easier manipulation
        input_grid = np.array(input_grid)
        # Create a mask for rows that only contain 0 and 1
        mask = np.all((input_grid == 0) | (input_grid == 1), axis=1)
        # Filter rows based on the mask
        return input_grid[mask]
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = ex["input"]
        expected_output = np.array(ex["output"])
        
        # Apply transformation
        result = transform(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(result, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = ex["input"]
        # Apply the same transformation logic
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions