import numpy as np

def solve_task(task: dict):
    def transform_grid(input_grid):
        output_grid = np.copy(input_grid)
        rows, cols = output_grid.shape
        
        # Extend '4' vertically
        for col in range(cols):
            # Find the first occurrence of '4' in the column
            for row in range(rows):
                if output_grid[row, col] == 4:
                    # Extend upwards and downwards
                    for r in range(rows):
                        if output_grid[r, col] == 0:
                            output_grid[r, col] = 4
                    break  # No need to check further in this column
        
        # Extend other numbers horizontally
        for row in range(rows):
            for col in range(cols):
                if output_grid[row, col] != 0 and output_grid[row, col] != 4:
                    num = output_grid[row, col]
                    # Extend left
                    for c in range(col-1, -1, -1):
                        if output_grid[row, c] == 0:
                            output_grid[row, c] = num
                        else:
                            break
                    # Extend right
                    for c in range(col+1, cols):
                        if output_grid[row, c] == 0:
                            output_grid[row, c] = num
                        else:
                            break
        
        return output_grid
    
    train = task.get("train", [])
    test = task.get("test", [])
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Transform the input grid
        transformed_output = transform_grid(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(transformed_output, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        # Apply the transformation logic
        result = transform_grid(input_grid)
        predictions.append(result.tolist())
    
    return predictions