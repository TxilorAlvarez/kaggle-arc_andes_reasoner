import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])
    
    def transform(input_grid):
        output_grid = np.zeros_like(input_grid)
        for i, row in enumerate(input_grid):
            if np.all(row == 5):
                output_grid[i] = row
            else:
                # Extract non-zero numbers excluding 5
                non_zero_numbers = [num for num in row if num != 0 and num != 5]
                if len(non_zero_numbers) >= 2:
                    first_fill = non_zero_numbers[0]
                    second_fill = non_zero_numbers[1]
                    
                    # Fill the first three columns with zeros
                    output_grid[i, :3] = 0
                    # Fourth column is always 5
                    output_grid[i, 3] = 5
                    # Fill the next three columns with the first non-zero number
                    output_grid[i, 4:7] = first_fill
                    # Fill the last four columns with the second non-zero number
                    output_grid[i, 7:] = second_fill
        return output_grid
    
    # 1. VALIDATION PHASE
    for ex in train:
        input_grid = np.array(ex["input"])
        expected_output = np.array(ex["output"])
        
        result = transform(input_grid)
        
        if not np.array_equal(result, expected_output):
            return None
    
    # 2. PREDICTION PHASE
    predictions = []
    for ex in test:
        input_grid = np.array(ex["input"])
        result = transform(input_grid)
        predictions.append(result.tolist())
    
    return predictions