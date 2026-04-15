import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(grid):
        grid = np.array(grid)
        output_grid = np.zeros_like(grid)
        
        # Identify rows with non-zero elements and create the pattern
        pattern = []
        for row in grid:
            non_zero_elements = row[row != 0]
            if non_zero_elements.size > 0:
                first_non_zero = non_zero_elements[0]
                pattern.append(np.full_like(row, first_non_zero))
        
        # Repeat the pattern to fill the output grid
        pattern_length = len(pattern)
        if pattern_length == 0:
            return output_grid
        
        for i in range(grid.shape[0]):
            output_grid[i] = pattern[i % pattern_length]
        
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