"""Shared plotting helper so every figure in the case study has a consistent style and is saved to disk."""

import os

import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are saved to disk, not shown interactively
import matplotlib.pyplot as plt


def plot_function_and_derivative(x, y, analytic_derivative, numeric_derivative, title, save_path):
    """
    Plot a function alongside its analytic and numerical derivatives on shared axes, and
    save the figure to `save_path` (parent directories are created if needed).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, label="f(x)", color="tab:blue")
    ax.plot(x, analytic_derivative, label="f'(x) — analytic", color="tab:green")
    ax.plot(x, numeric_derivative, label="f'(x) — numerical (central difference)", color="tab:red", linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
