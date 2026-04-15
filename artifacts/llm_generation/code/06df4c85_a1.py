import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        # Convert the grid to a numpy array for easy manipulation
        grid = np.array(grid)
        # Iterate over each row
        for i in range(grid.shape[0]):
            # If the row is not entirely filled with 1s
            if not np.all(grid[i] == 1):
                # Replace all non-1 values between the 1s with 0
                grid[i] = np.where(grid[i] == 1, 1, 0)
        return grid

    # Validate against training examples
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