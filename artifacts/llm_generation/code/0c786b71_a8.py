import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        # Convert the input grid to a numpy array
        input_grid = np.array(input_grid)
        
        # Extract rows from the input grid
        row1 = input_grid[0]
        row2 = input_grid[1]
        row3 = input_grid[2]
        
        # Construct the output grid based on the observed pattern
        output_grid = np.array([
            np.concatenate((row3[::-1], row3[::-1])),  # Last row mirrored horizontally
            np.concatenate((row1, row1)),              # First row repeated
            np.concatenate((row2[::-1], row2[::-1])),  # Second row mirrored horizontally
            np.concatenate((row2[::-1], row2[::-1])),  # Second row mirrored horizontally
            np.concatenate((row1, row1)),              # First row repeated
            np.concatenate((row3[::-1], row3[::-1]))   # Last row mirrored horizontally
        ])
        
        return output_grid
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Apply the transformation
        result = transform(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(result, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        # Apply the same transformation logic
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions