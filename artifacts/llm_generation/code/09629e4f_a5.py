import numpy as np

def solve_task(task: dict):
    def transform_grid(grid):
        transformed = np.zeros_like(grid)
        for i, row in enumerate(grid):
            if np.all(row == 5):  # If the row is the constant row of 5s
                transformed[i] = row
            else:
                # Find the first occurrence of 5
                idx_5 = np.where(row == 5)[0][0]
                if i < 3:  # Rows above the constant row
                    transformed[i, :idx_5] = 0
                    if idx_5 + 1 < len(row):
                        transformed[i, idx_5:] = row[idx_5 + 1]
                elif i > 3:  # Rows below the constant row
                    if idx_5 - 1 >= 0:
                        transformed[i, :idx_5] = row[idx_5 - 1]
                    transformed[i, idx_5:] = 0
        return transformed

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