import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    def apply_transformation(inp):
        # Create a copy of the input grid to modify
        output = np.zeros_like(inp)
        rows, cols = inp.shape
        
        # Iterate over each cell in the grid
        for r in range(rows):
            for c in range(cols):
                # If we find a 4, create a cross pattern
                if inp[r, c] == 4:
                    # Set the cross pattern
                    if r > 0 and c > 0:
                        output[r-1, c-1] = 4  # Top-left
                    if r > 0 and c < cols - 1:
                        output[r-1, c+1] = 4  # Top-right
                    if r < rows - 1 and c > 0:
                        output[r+1, c-1] = 4  # Bottom-left
                    if r < rows - 1 and c < cols - 1:
                        output[r+1, c+1] = 4  # Bottom-right
                    output[r, c] = 4  # Center

        return output

    # Validate against all training examples
    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        result = apply_transformation(inp)
        if not np.array_equal(result, expected):
            return None

    # Apply the rule to test examples
    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        result = apply_transformation(inp)
        predictions.append(result.tolist())

    return predictions