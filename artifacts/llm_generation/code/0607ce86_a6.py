import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        # Initialize an output grid with zeros
        output_grid = np.zeros_like(input_grid)
        
        # Iterate over each row in the input grid
        for i in range(input_grid.shape[0]):
            row = input_grid[i]
            # Check if the row contains the sequence (1, 2, 3) in order
            if contains_sequence(row, [1, 2, 3]) or np.all(row == 8):
                output_grid[i] = row
        
        return output_grid
    
    def contains_sequence(row, sequence):
        """Check if the row contains the sequence in order."""
        seq_len = len(sequence)
        seq_index = 0
        
        for num in row:
            if num == sequence[seq_index]:
                seq_index += 1
                if seq_index == seq_len:
                    return True
        
        return False
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        # Apply transformation
        result = transform(input_grid)
        
        # If transformation doesn't match expected_output, return None
        if not np.array_equal(result, expected_output):
            return None
        
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        # Apply same transformation logic
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions