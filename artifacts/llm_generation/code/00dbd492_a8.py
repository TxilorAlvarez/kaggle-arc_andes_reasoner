import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform_grid(input_grid, fill_color_1, fill_color_2):
        grid = input_grid.copy()
        rows, cols = grid.shape
        
        # Find the boundary of 2s
        top, bottom, left, right = None, None, None, None
        
        for r in range(rows):
            if 2 in grid[r, :]:
                top = r
                break
        
        for r in range(rows-1, -1, -1):
            if 2 in grid[r, :]:
                bottom = r
                break
        
        for c in range(cols):
            if 2 in grid[:, c]:
                left = c
                break
        
        for c in range(cols-1, -1, -1):
            if 2 in grid[:, c]:
                right = c
                break
        
        # Fill the inner region with the determined colors
        # Assuming a consistent pattern observed in the output
        for r in range(top+1, bottom):
            for c in range(left+1, right):
                if (r - top) % 2 == 0:
                    grid[r, c] = fill_color_1
                else:
                    grid[r, c] = fill_color_2
        
        return grid
    
    # Determine the fill colors from the training examples
    fill_color_1, fill_color_2 = None, None
    for ex in train:
        output_grid = np.array(ex["output"])
        unique_colors = np.unique(output_grid)
        pattern_colors = [color for color in unique_colors if color != 0 and color != 2]
        if len(pattern_colors) == 2:
            fill_color_1, fill_color_2 = pattern_colors
            break
    
    if fill_color_1 is None or fill_color_2 is None:
        return None
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        result = transform_grid(input_grid, fill_color_1, fill_color_2)
        
        if not np.array_equal(result, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        result = transform_grid(input_grid, fill_color_1, fill_color_2)
        predictions.append(result.tolist())
    
    return predictions