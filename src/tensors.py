"""NumPy tensor rank/shape/reshape demonstrations, used to sanity-check tensor-manipulation intuition."""

import numpy as np


def describe(array):
    """Return (shape, ndim) for an array — the two properties most relevant when wiring
    tensors between layers of a neural network."""
    array = np.asarray(array)
    return array.shape, array.ndim


def scalar_example():
    return np.array(42)


def vector_example():
    return np.array([42, 23, 453, 21, 32, 1, 3, 7])


def matrix_example():
    return np.array([[42, 23, 453], [34, 343, 24]])


def rank3_tensor_example():
    return np.array(
        [
            [[42, 23, 453], [34, 343, 24]],
            [[42, 23, 453], [34, 343, 24]],
            [[42, 23, 453], [34, 343, 24]],
            [[42, 23, 453], [34, 343, 24]],
        ]
    )


def reshape_and_transpose_example():
    """Reshape an (4, 2) matrix into (8, 1) and (2, 4), and transpose it back to (2, 4)."""
    x = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    return {
        "original": x,
        "reshaped_8x1": x.reshape(8, 1),
        "reshaped_2x4": x.reshape(2, 4),
        "transposed": x.T,
    }
