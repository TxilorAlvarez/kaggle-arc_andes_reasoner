import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Extract the relevant columns (1, 4, 5) from the input grid
        transformed_grid = input_grid[:, [1, 4, 5]]
        
        # Replace 1s with 2s
        transformed_grid[transformed_grid == 1] = 2
        
        # Check if the transformation matches the expected output
        if not np.array_equal(transformed_grid, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        
        # Apply the same transformation logic
        transformed_grid = input_grid[:, [1, 4, 5]]
        transformed_grid[transformed_grid == 1] = 2
        
        predictions.append(transformed_grid.tolist())
    
    return predictions