import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def flood_fill(grid, start, visited):
        stack = [start]
        region = []
        color = grid[start]
        while stack:
            x, y = stack.pop()
            if (x, y) in visited:
                continue
            visited.add((x, y))
            region.append((x, y))
            # Check all 4 directions
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                    if grid[nx, ny] == color and (nx, ny) not in visited:
                        stack.append((nx, ny))
        return region
    
    def extract_largest_block(input_grid):
        grid = np.array(input_grid)
        visited = set()
        largest_region = []
        
        for x in range(grid.shape[0]):
            for y in range(grid.shape[1]):
                if grid[x, y] != 0 and (x, y) not in visited:
                    region = flood_fill(grid, (x, y), visited)
                    if len(region) > len(largest_region):
                        largest_region = region
        
        if not largest_region:
            return np.array([[]])
        
        # Find the bounding box of the largest region
        rows, cols = zip(*largest_region)
        min_row, max_row = min(rows), max(rows)
        min_col, max_col = min(cols), max(cols)
        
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