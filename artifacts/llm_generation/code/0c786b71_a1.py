import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        # Convert the input grid to a numpy array
        input_grid = np.array(input_grid)
        m, n = input_grid.shape
        
        # Create the quadrants
        top_left = np.flipud(input_grid)  # Mirror vertically
        top_right = input_grid
        bottom_left = np.fliplr(input_grid)  # Mirror horizontally
        bottom_right = np.flipud(np.fliplr(input_grid))  # Mirror both
        
        # Construct the output grid
        top = np.hstack((top_left, top_right))
        bottom = np.hstack((bottom_left, bottom_right))
        output_grid = np.vstack((top, bottom))
        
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