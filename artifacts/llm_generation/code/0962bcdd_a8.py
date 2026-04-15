import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        # Create an output grid filled with zeros of the same shape as the input
        output_grid = np.zeros_like(input_grid)
        
        # Iterate over each cell in the grid
        for r in range(1, input_grid.shape[0] - 1):
            for c in range(1, input_grid.shape[1] - 1):
                # Check for a cross pattern
                if (input_grid[r, c] != 0 and
                    input_grid[r-1, c] != 0 and
                    input_grid[r+1, c] != 0 and
                    input_grid[r, c-1] != 0 and
                    input_grid[r, c+1] != 0):
                    
                    # Central number
                    center = input_grid[r, c]
                    # Surrounding number
                    surround = input_grid[r-1, c]
                    
                    # Place the numbers in the output grid to form the expanded pattern
                    output_grid[r, c] = center
                    output_grid[r-1, c] = output_grid[r+1, c] = output_grid[r, c-1] = output_grid[r, c+1] = surround
                    
                    # Expand the pattern
                    if r > 1:
                        output_grid[r-2, c] = surround
                    if r < input_grid.shape[0] - 2:
                        output_grid[r+2, c] = surround
                    if c > 1:
                        output_grid[r, c-2] = surround
                    if c < input_grid.shape[1] - 2:
                        output_grid[r, c+2] = surround
        
        return output_grid
    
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