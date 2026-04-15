import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        # Extract the non-zero sequence from the diagonal
        sequence = []
        n = grid.shape[0]
        for i in range(n):
            for j in range(n):
                if grid[i, j] != 0:
                    sequence.append(grid[i, j])
        
        # Ensure the sequence is not empty
        if not sequence:
            return grid
        
        # Create the output grid using the cyclic pattern of the sequence
        sequence_length = len(sequence)
        output_grid = np.zeros_like(grid)
        for i in range(n):
            for j in range(n):
                output_grid[i, j] = sequence[(i + j) % sequence_length]
        
        return output_grid

    # Validate the transformation on all training examples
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