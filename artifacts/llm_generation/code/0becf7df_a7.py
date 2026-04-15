import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(grid):
        # Create a copy of the grid to transform
        transformed_grid = np.zeros_like(grid)
        
        # Iterate over each row in the grid
        for r in range(grid.shape[0]):
            row = grid[r]
            # Find non-zero elements in the row
            non_zero_elements = row[row != 0]
            # Rearrange the non-zero elements according to the observed pattern
            if len(non_zero_elements) > 0:
                # The pattern involves shifting elements to the right
                # The shift amount is determined by the row index
                shift_amount = 1  # Based on observation, this is a constant shift
                shifted_elements = np.roll(non_zero_elements, shift_amount)
                # Place shifted elements back into the transformed grid
                transformed_grid[r, :len(shifted_elements)] = shifted_elements
        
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