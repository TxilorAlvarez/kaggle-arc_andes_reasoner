import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def extract_diagonal_pattern(grid):
        n = len(grid)
        m = len(grid[0])
        pattern = []
        
        # Start from the first non-zero element in the last column and move diagonally upwards
        for i in range(n):
            if grid[n-1-i][i] != 0:
                pattern.append(grid[n-1-i][i])
        
        # If no pattern is found, return an empty list
        return pattern

    def apply_pattern(grid, pattern):
        if not pattern:
            return grid  # If pattern is empty, return the grid unchanged
        
        n = len(grid)
        m = len(grid[0])
        pattern_length = len(pattern)
        result = np.zeros((n, m), dtype=int)
        for i in range(n):
            for j in range(m):
                result[i][j] = pattern[(i + j) % pattern_length]
        return result

    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        pattern = extract_diagonal_pattern(input_grid)
        result = apply_pattern(input_grid, pattern)
        
        if not np.array_equal(result, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        pattern = extract_diagonal_pattern(input_grid)
        result = apply_pattern(input_grid, pattern)
        predictions.append(result.tolist())
    
    return predictions