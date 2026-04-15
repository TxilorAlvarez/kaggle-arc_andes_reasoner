import numpy as np

def solve_task(task: dict):
    def transform(input_grid):
        rows, cols = input_grid.shape
        output_segments = []
        
        i = 0
        while i < rows:
            # Check if the row is a separator (all same non-zero number)
            if np.all(input_grid[i] == input_grid[i][0]) and input_grid[i][0] != 0:
                i += 1
                continue
            
            # Collect non-zero segments until we hit a separator
            segment = []
            while i < rows and not (np.all(input_grid[i] == input_grid[i][0]) and input_grid[i][0] != 0):
                non_zero_elements = input_grid[i][input_grid[i] != 0]
                if non_zero_elements.size > 0:
                    segment.append(non_zero_elements.tolist())
                i += 1
            
            if segment:
                output_segments.extend(segment)
        
        # Determine the maximum length of any segment
        if output_segments:
            max_length = max(len(segment) for segment in output_segments)
            # Pad each segment to the maximum length with zeros
            padded_segments = [segment + [0] * (max_length - len(segment)) for segment in output_segments]
            return np.array(padded_segments)
        else:
            return np.empty((0, 0), dtype=int)  # Return an empty array if no segments found
    
    # 1. VALIDATION PHASE
    for ex in task['train']:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        result = transform(input_grid)
        
        if not np.array_equal(result, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in task['test']:
        input_grid = np.array(ex["input"])
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions