import numpy as np

def solve_task(task: dict):
    def transform_grid(grid):
        output = np.copy(grid)
        rows, cols = grid.shape
        
        for col in range(cols):
            for row in range(rows):
                if grid[row, col] != 0:
                    # Extend upwards until another non-zero or boundary
                    for r in range(row - 1, -1, -1):
                        if grid[r, col] == 0:
                            output[r, col] = grid[row, col]
                        else:
                            break
                    # Extend downwards until another non-zero or boundary
                    for r in range(row + 1, rows):
                        if grid[r, col] == 0:
                            output[r, col] = grid[row, col]
                        else:
                            break
                    # Horizontal influence: extend horizontally if part of a specific pattern
                    # This is a simplified assumption based on the observed pattern.
                    if col > 0 and grid[row, col - 1] == 0:
                        output[row, col - 1] = grid[row, col]
                    if col < cols - 1 and grid[row, col + 1] == 0:
                        output[row, col + 1] = grid[row, col]
        return output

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