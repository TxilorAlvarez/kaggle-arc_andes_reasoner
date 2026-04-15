import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(grid):
        grid = np.array(grid)
        output_grid = np.zeros_like(grid)
        
        # Iterate over each row in the grid
        for i, row in enumerate(grid):
            # Find non-zero elements in the row
            non_zero_elements = row[row != 0]
            if non_zero_elements.size > 0:
                # Use the first non-zero element to fill the row
                first_non_zero = non_zero_elements[0]
                output_grid[i] = first_non_zero
        
        return output_grid
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        result = transform(input_grid)
        
        if not np.array_equal(result, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions