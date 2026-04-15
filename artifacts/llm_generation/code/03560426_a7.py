import numpy as np

def solve_task(task: dict):
    def transform(input_grid):
        # Find all unique colors in the grid, excluding zero
        unique_colors = np.unique(input_grid[input_grid > 0])
        
        # Initialize an empty grid for the output
        output_grid = np.zeros_like(input_grid)
        
        # We will store regions as tuples of (min_row, max_row, min_col, max_col, color)
        regions = []
        
        for color in unique_colors:
            # Find all positions of the current color
            rows, cols = np.where(input_grid == color)
            
            # Determine the bounding box of the current region
            min_row, max_row = rows.min(), rows.max()
            min_col, max_col = cols.min(), cols.max()
            
            # Store the region
            regions.append((min_row, max_row, min_col, max_col, color))
        
        # Sort regions by the top-left corner (min_row, min_col)
        # The sorting here should be based on the specific pattern observed in the output
        # For now, let's assume the order is top-down, left-right based on the output pattern
        regions.sort(key=lambda x: (x[0], x[2]))
        
        # Place regions in the output grid
        row_offset = 0
        for min_row, max_row, min_col, max_col, color in regions:
            region_height = max_row - min_row + 1
            region_width = max_col - min_col + 1
            
            # Place the region starting from the current row_offset
            output_grid[row_offset:row_offset + region_height, min_col:min_col + region_width] = color
            
            # Update the row_offset for the next region
            row_offset += region_height
        
        return output_grid
    
    # 1. VALIDATION PHASE
    for ex in task["train"]:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Transform the input grid
        result = transform(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(result, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in task["test"]:
        input_grid = np.array(ex["input"])
        # Apply the transformation logic
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions