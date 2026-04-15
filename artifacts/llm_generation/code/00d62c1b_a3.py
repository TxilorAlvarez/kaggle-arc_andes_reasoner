import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        grid = np.array(grid)
        output = grid.copy()
        rows, cols = grid.shape
        
        for r in range(1, rows - 1):
            for c in range(1, cols - 1):
                if grid[r, c] == 3:
                    # Check if surrounded by 3s in all four directions
                    if (grid[r-1, c] == 3 and grid[r+1, c] == 3 and
                        grid[r, c-1] == 3 and grid[r, c+1] == 3):
                        output[r, c] = 4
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