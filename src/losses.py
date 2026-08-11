"""Loss functions with corrected, tested analytic derivatives (no deep-learning framework dependency)."""

import numpy as np


def mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean((y_pred - y_true) ** 2)


def mse_derivative(y_true, y_pred):
    """d(MSE)/d(y_pred) = 2 * (y_pred - y_true) / N."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return 2.0 * (y_pred - y_true) / y_true.size


def binary_cross_entropy(y_true, y_pred, eps=1e-7):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), eps, 1.0 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))


def binary_cross_entropy_derivative(y_true, y_pred, eps=1e-7):
    """d(BCE)/d(y_pred) = (y_pred - y_true) / (y_pred * (1 - y_pred) * N)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), eps, 1.0 - eps)
    return (y_pred - y_true) / (y_pred * (1.0 - y_pred) * y_true.size)


LOSSES = {
    "mse": (mse, mse_derivative),
    "binary_cross_entropy": (binary_cross_entropy, binary_cross_entropy_derivative),
}
