import numpy as np

def solve_task(task: dict):
    def find_shift(input_grid, output_grid):
        # Find the positions of '2' in input and output grids
        input_rows, input_cols = np.where(input_grid == 2)
        output_rows, output_cols = np.where(output_grid == 2)
        
        # Calculate the shift based on the first occurrence of '2'
        if len(input_rows) > 0 and len(output_rows) > 0:
            shift_row = output_rows[0] - input_rows[0]
            shift_col = output_cols[0] - input_cols[0]
            return shift_row, shift_col
        return 0, 0

    def transform_grid(grid, shift_row, shift_col):
        # Create a new grid with the same shape
        new_grid = np.zeros_like(grid)
        
        # Copy over the '8's from the original grid
        new_grid[grid == 8] = 8
        
        # Find the positions of '2' in the input grid
        rows, cols = np.where(grid == 2)
        
        # Apply the shift to '2' positions
        for r, c in zip(rows, cols):
            new_r = r + shift_row
            new_c = c + shift_col
            if 0 <= new_r < grid.shape[0] and 0 <= new_c < grid.shape[1]:
                new_grid[new_r, new_c] = 2
        
        return new_grid

    train = task.get("train", [])
    test = task.get("test", [])

    # Validate the transformation on all training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        shift_row, shift_col = find_shift(inp, expected)
        result = transform_grid(inp, shift_row, shift_col)
        if not np.array_equal(result, expected):
            return None

    # Apply the transformation to the test cases
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        # Use the shift determined from the training examples
        shift_row, shift_col = find_shift(inp, inp)  # Use the input grid to determine shift
        result = transform_grid(inp, shift_row, shift_col)
        predictions.append(result.tolist())

    return predictions