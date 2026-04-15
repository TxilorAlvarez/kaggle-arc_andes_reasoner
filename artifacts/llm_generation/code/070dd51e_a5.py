import numpy as np

def solve_task(task: dict):
    def transform_grid(grid):
        output = np.copy(grid)
        rows, cols = grid.shape
        
        for row in range(rows):
            for col in range(cols):
                if grid[row, col] != 0:
                    # Extend upwards
                    for r in range(row - 1, -1, -1):
                        if grid[r, col] == 0:
                            output[r, col] = grid[row, col]
                        else:
                            break
                    # Extend downwards
                    for r in range(row + 1, rows):
                        if grid[r, col] == 0:
                            output[r, col] = grid[row, col]
                        else:
                            break
                    # Check for horizontal extension in the specific pattern
                    if row > 0 and row < rows - 1:
                        if grid[row - 1, col] == 0 and grid[row + 1, col] == 0:
                            for c in range(col - 1, -1, -1):
                                if grid[row, c] == 0:
                                    output[row, c] = grid[row, col]
                                else:
                                    break
                            for c in range(col + 1, cols):
                                if grid[row, c] == 0:
                                    output[row, c] = grid[row, col]
                                else:
                                    break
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