import numpy as np

def solve_task(task: dict):
    def transform(input_grid):
        output_grid = np.zeros_like(input_grid)
        current_label = 1
        
        # Iterate over each column to find vertical segments of 5s
        for col in range(input_grid.shape[1]):
            # Check for contiguous vertical segments of 5s
            in_segment = False
            for row in range(input_grid.shape[0]):
                if input_grid[row, col] == 5:
                    if not in_segment:
                        # Start of a new segment
                        in_segment = True
                        # Assign a new label
                        current_label += 1
                    # Label the current position
                    output_grid[row, col] = current_label
                else:
                    # End of a segment
                    in_segment = False
        
        # Adjust labels to start from 1
        unique_labels = np.unique(output_grid[output_grid > 0])
        label_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels, start=1)}
        
        for old_label, new_label in label_map.items():
            output_grid[output_grid == old_label] = new_label
        
        return output_grid
    
    # 1. VALIDATION PHASE
    for ex in task["train"]:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Apply the transformation
        result = transform(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(result, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in task["test"]:
        input_grid = np.array(ex["input"])
        # Apply the same transformation logic
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions