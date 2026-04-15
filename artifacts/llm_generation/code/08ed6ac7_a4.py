import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        grid = np.array(grid)
        output = grid.copy()
        current_number = 1
        
        # Traverse columns from right to left
        for col in range(grid.shape[1] - 1, -1, -1):
            # Traverse rows from top to bottom
            for row in range(grid.shape[0]):
                if grid[row, col] == 5:
                    output[row, col] = current_number
                    current_number += 1
        
        return output

    # Validate the transformation on training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = transform_grid(inp)
        if not np.array_equal(result, expected):
            return None

    # Apply the transformation to test examples
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = transform_grid(inp)
        predictions.append(result.tolist())

    return predictions