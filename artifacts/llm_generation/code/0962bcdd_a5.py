import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        output = np.zeros_like(grid)
        rows, cols = grid.shape

        for i in range(rows):
            for j in range(cols):
                if grid[i, j] != 0:
                    main_num = grid[i, j]
                    # Determine the secondary number
                    secondary_num = None
                    if i > 0 and j > 0 and grid[i-1, j-1] != 0:
                        secondary_num = grid[i-1, j-1]
                    elif i > 0 and j < cols - 1 and grid[i-1, j+1] != 0:
                        secondary_num = grid[i-1, j+1]
                    elif i < rows - 1 and j > 0 and grid[i+1, j-1] != 0:
                        secondary_num = grid[i+1, j-1]
                    elif i < rows - 1 and j < cols - 1 and grid[i+1, j+1] != 0:
                        secondary_num = grid[i+1, j+1]
                    
                    if secondary_num is not None:
                        # Place the main number
                        output[i, j] = main_num
                        # Place the secondary numbers around it
                        if i > 0:
                            output[i-1, j] = secondary_num
                        if i < rows - 1:
                            output[i+1, j] = secondary_num
                        if j > 0:
                            output[i, j-1] = secondary_num
                        if j < cols - 1:
                            output[i, j+1] = secondary_num

        return output

    # Validate against training examples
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