import matplotlib.pyplot as plt
import numpy as np
from src.io import Grid

def plot_grid(ax, grid: Grid, title: str = ""):
    """Plotea grid en un axes existente."""
    g = np.array(grid.grid)
    ax.imshow(g, cmap='tab10', interpolation='nearest')
    ax.set_title(title)
    ax.axis('off')

def plot_task(task: dict, task_id: str):
    """Plotea task completo."""
    n_train = len(task['train'])
    n_test = len(task['test'])
    fig, axs = plt.subplots(2, n_train + n_test, figsize=(5 * (n_train + n_test), 10))
    if n_train + n_test == 1:
        axs = axs.reshape(2, 1)  # Fix para single subplot

    # Train inputs/outputs
    for i, ex in enumerate(task['train']):
        plot_grid(axs[0, i], ex['input'], f"T{i+1} In")
        plot_grid(axs[1, i], ex['output'], f"T{i+1} Out")

    # Test inputs
    for i, inp in enumerate(task['test']):
        plot_grid(axs[0, n_train + i], inp, f"Test {i+1} In")

    plt.suptitle(f"Task {task_id}", fontsize=16)
    plt.tight_layout()
    plt.show()