import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        # Extract the first 6 rows
        sub_grid = input_grid[:6, :]
        # Replace 2 with 8
        transformed_grid = np.where(sub_grid == 2, 8, sub_grid)
        
        # Rearrange rows to match the pattern
        # Based on observed pattern, we need to rearrange the rows
        rearranged_grid = np.zeros_like(transformed_grid)
        rearranged_grid[0] = transformed_grid[0]
        rearranged_grid[1] = transformed_grid[2]
        rearranged_grid[2] = transformed_grid[4]
        rearranged_grid[3] = transformed_grid[1]
        rearranged_grid[4] = transformed_grid[3]
        rearranged_grid[5] = transformed_grid[5]
        
        return rearranged_grid
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Transform the input grid
        transformed_grid = transform(input_grid)
        
        # Validate against expected output
        if not np.array_equal(transformed_grid, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        # Apply the transformation logic
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions