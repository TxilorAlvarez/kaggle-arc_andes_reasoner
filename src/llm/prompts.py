"""
src/llm/prompts.py
Prompts para generacion de solvers ARC con GPT-4o.
"""

ARC_SOLVER_PROMPT = """You are an expert ARC (Abstraction and Reasoning Corpus) solver.

TASK: Write a Python function that transforms input grids into output grids.

TRAINING EXAMPLES:
{train_examples}

TEST INPUT SHAPES:
{test_shape}

INSTRUCTIONS:
1. Analyze the training examples carefully.
2. Find the transformation rule that converts each input to its output.
3. Write a function called solve_task that applies this rule.

STRICT RULES:
- Use ONLY Python standard library and numpy.
- Do NOT import scipy, pandas, PIL, cv2, skimage, networkx, or any external library.
- Do NOT use print statements.
- Return None if you cannot solve the task.

THINK STEP BY STEP before writing code:
- What objects exist in the input grid?
- How does the output differ from the input?
- Is there a color mapping, spatial transformation, symmetry, or pattern?
- Does the output size change compared to input?

REQUIRED CODE STRUCTURE:
import numpy as np

def solve_task(task: dict):
    train = task.get("train", [])
    test = task.get("test", [])

    for ex in train:
        inp = np.array(ex["input"])
        expected = np.array(ex["output"])
        # Apply your rule to inp
        # If result != expected, return None

    predictions = []
    for ex in test:
        inp = np.array(ex["input"])
        # Apply your rule
        # predictions.append(result.tolist())

    return predictions

Write the complete solve_task function now:
"""