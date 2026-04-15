import numpy as np
from scipy.ndimage import label

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Find connected components of 8s
        structure = np.array([[1, 1, 1],
                              [1, 1, 1],
                              [1, 1, 1]])
        labeled, num_features = label(input_grid == 8, structure=structure)
        
        # Map each component to a unique color starting from 1
        output_grid = np.zeros_like(input_grid)
        for i in range(1, num_features + 1):
            output_grid[labeled == i] = i
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(output_grid, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        
        # Apply same transformation logic
        labeled, num_features = label(input_grid == 8, structure=structure)
        
        # Map each component to a unique color starting from 1
        result = np.zeros_like(input_grid)
        for i in range(1, num_features + 1):
            result[labeled == i] = i
        
        predictions.append(result.tolist())
    
    return predictions