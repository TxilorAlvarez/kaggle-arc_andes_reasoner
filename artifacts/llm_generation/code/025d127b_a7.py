import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        rows, cols = input_grid.shape
        output_grid = np.zeros_like(input_grid)
        
        for r in range(rows):
            # Iterate over each row
            c = 0
            while c < cols:
                if input_grid[r, c] != 0:
                    # Start of a block of non-zero elements
                    start = c
                    while c < cols and input_grid[r, c] != 0:
                        c += 1
                    # End of the block is `c`
                    end = c
                    # Shift the block left by one position if possible
                    if start > 0:
                        output_grid[r, start-1:end-1] = input_grid[r, start:end]
                else:
                    c += 1
        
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