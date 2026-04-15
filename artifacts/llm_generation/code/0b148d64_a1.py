import numpy as np
from scipy.ndimage import label

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def extract_largest_block(input_grid):
        # Convert input grid to numpy array
        grid = np.array(input_grid)
        
        # Find all non-zero regions
        labeled_grid, num_features = label(grid > 0)
        
        # If no features found, return an empty grid
        if num_features == 0:
            return np.array([[]])
        
        # Find the largest region
        largest_region_size = 0
        largest_region_label = 0
        for region_label in range(1, num_features + 1):
            region_size = np.sum(labeled_grid == region_label)
            if region_size > largest_region_size:
                largest_region_size = region_size
                largest_region_label = region_label
        
        # Extract the largest region
        largest_region_mask = (labeled_grid == largest_region_label)
        
        # Find the bounding box of the largest region
        rows, cols = np.where(largest_region_mask)
        min_row, max_row = rows.min(), rows.max()
        min_col, max_col = cols.min(), cols.max()
        
        # Extract the subgrid
        subgrid = grid[min_row:max_row+1, min_col:max_col+1]
        
        return subgrid

    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Extract the largest block
        result = extract_largest_block(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(result, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        # Apply same transformation logic
        result = extract_largest_block(input_grid)
        predictions.append(result.tolist())
    
    return predictions