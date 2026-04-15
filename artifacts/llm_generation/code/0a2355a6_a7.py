import numpy as np

def flood_fill(input_grid, x, y, label, visited, output_grid):
    """Perform flood fill to label connected components."""
    stack = [(x, y)]
    while stack:
        cx, cy = stack.pop()
        if (0 <= cx < input_grid.shape[0] and 0 <= cy < input_grid.shape[1] and
            input_grid[cx, cy] == 8 and not visited[cx, cy]):
            visited[cx, cy] = True
            output_grid[cx, cy] = label
            # Add neighbors to stack
            stack.extend([(cx-1, cy), (cx+1, cy), (cx, cy-1), (cx, cy+1)])

def label_connected_components(input_grid):
    """Label connected components of 8s in the grid."""
    visited = np.zeros_like(input_grid, dtype=bool)
    label = 1
    output_grid = np.zeros_like(input_grid)
    
    for x in range(input_grid.shape[0]):
        for y in range(input_grid.shape[1]):
            if input_grid[x, y] == 8 and not visited[x, y]:
                flood_fill(input_grid, x, y, label, visited, output_grid)
                label += 1
    
    return output_grid

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Label connected components
        output_grid = label_connected_components(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(output_grid, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        
        # Apply same transformation logic
        result = label_connected_components(input_grid)
        
        predictions.append(result.tolist())
    
    return predictions