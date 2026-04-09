import matplotlib.pyplot as plt
import numpy as np
from typing import Any

from src.grid_ops import grid_to_list


def _extract_grid(x: Any):
    """
    Soporta:
    - Grid
    - {"input": Grid}
    - {"output": Grid}
    - lista de listas
    """
    if isinstance(x, dict):
        if "input" in x:
            return x["input"]
        if "output" in x:
            return x["output"]
    return x


def plot_grid(ax, grid, title: str = ""):
    """Plotea una grilla en un axes existente."""
    g = grid_to_list(_extract_grid(grid))

    if not g:
        g = [[0]]

    arr = np.array(g, dtype=int)
    ax.imshow(arr, cmap="tab10", interpolation="nearest", vmin=0, vmax=9)
    ax.set_title(title)
    ax.axis("off")


def plot_task(task: dict, task_id: str):
    """
    Plotea una task ARC completa:
    - fila 1: train inputs + test inputs
    - fila 2: train outputs + espacios vacíos para test
    """
    train_examples = task.get("train", [])
    test_examples = task.get("test", [])

    n_train = len(train_examples)
    n_test = len(test_examples)
    n_cols = max(1, n_train + n_test)

    fig, axs = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))

    if n_cols == 1:
        axs = np.array(axs).reshape(2, 1)

    # Limpiar todo primero
    for r in range(2):
        for c in range(n_cols):
            axs[r, c].axis("off")

    # Train
    for i, ex in enumerate(train_examples):
        if isinstance(ex, dict):
            plot_grid(axs[0, i], ex.get("input"), f"T{i+1} In")
            plot_grid(axs[1, i], ex.get("output"), f"T{i+1} Out")

    # Test
    for i, ex in enumerate(test_examples):
        col = n_train + i
        if isinstance(ex, dict):
            plot_grid(axs[0, col], ex.get("input"), f"Test {i+1} In")
        else:
            plot_grid(axs[0, col], ex, f"Test {i+1} In")
        axs[1, col].set_title(f"Test {i+1} Out ?")
        axs[1, col].axis("off")

    plt.suptitle(f"Task {task_id}", fontsize=16)
    plt.tight_layout()
    plt.show()