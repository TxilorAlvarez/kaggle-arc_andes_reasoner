import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(grid):
        # Create an empty grid of the same shape
        transformed_grid = np.zeros_like(grid)
        
        # Get the shape of the grid
        rows, cols = grid.shape
        
        # Iterate over each element in the grid
        for r in range(rows):
            for c in range(cols):
                if grid[r, c] != 0:
                    # Calculate new position based on observed pattern
                    # This is a custom transformation based on the training examples
                    if r < 5:
                        new_r = r + 1
                        new_c = c + 1
                    else:
                        new_r = r - 1
                        new_c = c - 1
                    
                    # Ensure indices are within bounds
                    if new_r < rows and new_c < cols and new_r >= 0 and new_c >= 0:
                        transformed_grid[new_r, new_c] = grid[r, c]
        
        return transformed_grid
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Transform the input grid
        result = transform(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(result, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        # Apply the same transformation logic
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions