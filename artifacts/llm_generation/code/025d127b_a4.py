import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def shift_right(grid):
        # Create a new grid to store the result
        result = np.zeros_like(grid)
        for i, row in enumerate(grid):
            # Find non-zero elements
            non_zero_indices = np.nonzero(row)[0]
            if len(non_zero_indices) > 0:
                # Shift non-zero elements to the right by one
                shifted_indices = non_zero_indices + 1
                # Only keep indices that are within bounds
                valid_indices = shifted_indices[shifted_indices < len(row)]
                # Map original non-zero elements to valid shifted positions
                result[i, valid_indices] = row[non_zero_indices[:len(valid_indices)]]
        return result

    # Validate the transformation on training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = shift_right(inp)
        if not np.array_equal(result, expected):
            return None

    # Apply the transformation to test examples
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = shift_right(inp)
        predictions.append(result.tolist())

    return predictions