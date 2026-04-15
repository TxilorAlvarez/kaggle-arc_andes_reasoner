import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        
        # Apply the transformation rule
        result = inp.copy()
        result[0, :] = 0  # Set the first row to zero
        result[-1, :] = 0  # Set the last row to zero
        
        # Check if the result matches the expected output
        if not np.array_equal(result, expected):
            return None

    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        
        # Apply the transformation rule
        result = inp.copy()
        result[0, :] = 0  # Set the first row to zero
        result[-1, :] = 0  # Set the last row to zero
        
        predictions.append(result.tolist())

    return predictions