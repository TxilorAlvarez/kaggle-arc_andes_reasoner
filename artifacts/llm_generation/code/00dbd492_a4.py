import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid, fill_value):
        grid = np.array(grid)
        # Find the bounding box of the `2`s
        rows, cols = grid.shape
        top, bottom, left, right = None, None, None, None
        
        for r in range(rows):
            if 2 in grid[r]:
                if top is None:
                    top = r
                bottom = r
        
        for c in range(cols):
            if 2 in grid[:, c]:
                if left is None:
                    left = c
                right = c
        
        # Fill the inner rectangle
        result = grid.copy()
        result[top+1:bottom, left+1:right] = fill_value
        return result

    # Validate against training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        
        # Determine the fill value from the expected output
        unique_values = np.unique(expected)
        fill_values = unique_values[(unique_values != 0) & (unique_values != 2)]
        
        if len(fill_values) != 1:
            return None  # If there's not exactly one fill value, the pattern is not clear
        
        fill_value = fill_values[0]
        
        result = transform_grid(inp, fill_value)
        if not np.array_equal(result, expected):
            return None

    # Apply to test cases
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        
        # Use the fill value from the first training example (assuming consistency)
        first_train_output = np.array(train[0]["output"])
        unique_values = np.unique(first_train_output)
        fill_values = unique_values[(unique_values != 0) & (unique_values != 2)]
        
        if len(fill_values) != 1:
            return None  # If there's not exactly one fill value, the pattern is not clear
        
        fill_value = fill_values[0]
        
        result = transform_grid(inp, fill_value)
        predictions.append(result.tolist())

    return predictions