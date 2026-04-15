import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform(input_grid):
        # Initialize an output grid of zeros with the same number of rows and 3 columns
        output_grid = np.zeros((input_grid.shape[0], 3), dtype=int)
        
        # Iterate over each row
        for i in range(input_grid.shape[0]):
            # Check the elements around the '5' (which is at index 3)
            if input_grid[i, 2] == 1 and input_grid[i, 4] == 1:
                output_grid[i, 1] = 2
            else:
                output_grid[i, 1] = 0
        
        return output_grid

    # Validate the transformation on the training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = transform(inp)
        if not np.array_equal(result, expected):
            return None

    # Apply the transformation to the test examples
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = transform(inp)
        predictions.append(result.tolist())

    return predictions