import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def transform_grid(grid):
        grid = grid.copy()
        for i in range(grid.shape[0]):
            row = grid[i]
            segments = []
            j = 0
            while j < len(row):
                if row[j] == 2:
                    # Start of a segment
                    start = j
                    while j < len(row) and row[j] == 2:
                        j += 1
                    # End of a segment
                    end = j
                    segments.append((start, end))
                else:
                    j += 1
            
            # Extend each segment
            for start, end in segments:
                # Extend to the left
                l = start
                while l > 0 and row[l-1] == 0:
                    row[l-1] = 2
                    l -= 1
                # Extend to the right
                r = end
                while r < len(row) and row[r] == 0:
                    row[r] = 2
                    r += 1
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