import numpy as np

def solve_task(task: dict):
    def transform_grid(grid, shift_row, shift_col):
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
        new_min_row = min_row + shift_row
        new_min_col = min_col + shift_col
        
        # Ensure we don't go out of bounds
        if (new_min_row + (max_row - min_row) < grid.shape[0]) and (new_min_col + (max_col - min_col) < grid.shape[1]):
            new_grid[new_min_row:new_min_row + (max_row - min_row) + 1, new_min_col:new_min_col + (max_col - min_col) + 1] = pattern
        
        # Copy over the '8's from the original grid
        new_grid[grid == 8] = 8
        
        return new_grid
    
    train = task.get("train", [])
    test = task.get("test", [])

    # Determine the shift values from the first training example
    # This assumes the shift is consistent across all examples
    first_input = np.array(train[0]["input"])
    first_output = np.array(train[0]["output"])
    
    # Find the shift by comparing the positions of '2's in input and output
    input_rows, input_cols = np.where(first_input == 2)
    output_rows, output_cols = np.where(first_output == 2)
    
    shift_row = output_rows[0] - input_rows[0]
    shift_col = output_cols[0] - input_cols[0]

    # Validate the transformation on all training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = transform_grid(inp, shift_row, shift_col)
        if not np.array_equal(result, expected):
            return None

    # Apply the transformation to the test cases
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = transform_grid(inp, shift_row, shift_col)
        predictions.append(result.tolist())

    return predictions