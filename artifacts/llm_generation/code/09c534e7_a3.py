import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform_grid(input_grid):
        output_grid = np.copy(input_grid)
        rows, cols = input_grid.shape
        
        # Iterate over the grid to find numbers 2, 3, and 4
        for r in range(rows):
            for c in range(cols):
                if input_grid[r, c] in {2, 3, 4}:  # Target numbers to expand
                    # Expand the number into adjacent 1s
                    for dr in range(-1, 2):
                        for dc in range(-1, 2):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < rows and 0 <= nc < cols:
                                if input_grid[nr, nc] == 1:
                                    output_grid[nr, nc] = input_grid[r, c]
        
        return output_grid

    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        transformed_output = transform_grid(input_grid)
        
        if not np.array_equal(transformed_output, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        result = transform_grid(input_grid)
        predictions.append(result.tolist())
    
    return predictions