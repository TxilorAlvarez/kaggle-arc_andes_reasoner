import numpy as np

def solve_task(task: dict):
    def transform_grid(grid):
        # Find the bounding box of the '2' pattern
        rows, cols = np.where(grid == 2)
        if len(rows) == 0 or len(cols) == 0:
            return grid.copy()  # No '2' pattern found, return the grid as is
        
        # Calculate the bounding box
        min_row, max_row = rows.min(), rows.max()
        min_col, max_col = cols.min(), cols.max()
        
        # Extract the '2' pattern
        pattern = grid[min_row:max_row+1, min_col:max_col+1]
        
        # Create a new grid with the same shape
        new_grid = np.zeros_like(grid)
        
        # Place the pattern in the new position
        # For this task, we will shift the pattern to the right by 3 columns
        # This is derived from the examples provided
        new_min_col = min_col + 3
        
        # Ensure we don't go out of bounds
        if new_min_col + (max_col - min_col) < grid.shape[1]:
            new_grid[min_row:max_row+1, new_min_col:new_min_col + (max_col - min_col) + 1] = pattern
        
        # Copy over the '8's from the original grid
        new_grid[grid == 8] = 8
        
        return new_grid
    
    train = task.get("train", [])
    test = task.get("test", [])

    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = transform_grid(inp)
        if not np.array_equal(result, expected):
            return None

    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = transform_grid(inp)
        predictions.append(result.tolist())

    return predictions