import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        grid = np.array(grid)
        output = grid.copy()
        rows, cols = grid.shape
        
        # Check horizontal lines
        for r in range(rows):
            start = None
            for c in range(cols):
                if grid[r, c] == 3:
                    if start is None:
                        start = c
                else:
                    if start is not None:
                        if c - start > 2:  # More than 2 consecutive 3s
                            output[r, start+1:c-1] = 4
                        start = None
            # Check if the line ends at the last column
            if start is not None and cols - start > 2:
                output[r, start+1:cols-1] = 4

        # Check vertical lines
        for c in range(cols):
            start = None
            for r in range(rows):
                if grid[r, c] == 3:
                    if start is None:
                        start = r
                else:
                    if start is not None:
                        if r - start > 2:  # More than 2 consecutive 3s
                            output[start+1:r-1, c] = 4
                        start = None
            # Check if the line ends at the last row
            if start is not None and rows - start > 2:
                output[start+1:rows-1, c] = 4

        return output

    # Validate against all training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = transform_grid(inp)
        if not np.array_equal(result, expected):
            return None

    # Apply the transformation to the test examples
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = transform_grid(inp)
        predictions.append(result.tolist())

    return predictions