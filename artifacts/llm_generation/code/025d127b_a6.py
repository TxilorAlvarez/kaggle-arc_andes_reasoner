import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        rows, cols = input_grid.shape
        output_grid = np.zeros_like(input_grid)
        
        for r in range(rows):
            # Find all non-zero elements in the row
            non_zero_indices = np.where(input_grid[r] != 0)[0]
            if non_zero_indices.size > 0:
                # Shift the non-zero elements left by one position
                new_indices = non_zero_indices - 1
                # Ensure we don't go out of bounds
                new_indices = new_indices[new_indices >= 0]
                output_grid[r, new_indices] = input_grid[r, non_zero_indices[:len(new_indices)]]
        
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