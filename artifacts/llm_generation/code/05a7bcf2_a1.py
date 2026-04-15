import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        grid = grid.copy()
        for i in range(grid.shape[0]):
            row = grid[i]
            # Find all segments of 2s
            start = None
            for j in range(grid.shape[1]):
                if row[j] == 2:
                    if start is None:
                        start = j
                else:
                    if start is not None:
                        # Extend the segment from start to j-1
                        for k in range(start, j):
                            # Extend left
                            l = k
                            while l > 0 and row[l-1] == 0:
                                row[l-1] = 2
                                l -= 1
                            # Extend right
                            r = k
                            while r < grid.shape[1] - 1 and row[r+1] == 0:
                                row[r+1] = 2
                                r += 1
                        start = None
            # If the row ends with a segment of 2s
            if start is not None:
                for k in range(start, grid.shape[1]):
                    # Extend left
                    l = k
                    while l > 0 and row[l-1] == 0:
                        row[l-1] = 2
                        l -= 1
        return grid

    # Validate against training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = transform_grid(inp)
        if not np.array_equal(result, expected):
            return None

    # Apply the rule to test examples
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = transform_grid(inp)
        predictions.append(result.tolist())

    return predictions