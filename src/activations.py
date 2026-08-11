"""Activation functions used in neural networks, with their closed-form analytic derivatives."""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1.0 - s)


def relu(x):
    return np.maximum(0.0, x)


def relu_derivative(x):
    # Undefined at x == 0; the common sub-gradient convention (0) is used, matching most
    # deep-learning frameworks (e.g. PyTorch, TensorFlow).
    return np.where(x > 0, 1.0, 0.0)


def tanh(x):
    return np.tanh(x)


def tanh_derivative(x):
    return 1.0 - np.tanh(x) ** 2


def step(x):
    """Heaviside step / binary threshold activation."""
    return np.piecewise(x, [x < 0.0, x >= 0.0], [0.0, 1.0])


def step_derivative(x):
    """
    The true derivative of the step function is a Dirac delta at x = 0 (infinite, zero
    measure) and 0 everywhere else — it cannot be represented as a finite array. This
    returns 0 everywhere, which is what finite-difference sampling also converges to away
    from the discontinuity; the disagreement at x = 0 is a documented, expected limitation
    (see README "Limitations").
    """
    return np.zeros_like(x, dtype=float)


# Registry used by tests and scripts/run_analysis.py to iterate over every activation
# without duplicating the function list in multiple places.
ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "relu": (relu, relu_derivative),
    "tanh": (tanh, tanh_derivative),
    "step": (step, step_derivative),
}
