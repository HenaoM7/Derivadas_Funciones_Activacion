import numpy as np

from src.losses import binary_cross_entropy, binary_cross_entropy_derivative, mse, mse_derivative


def test_mse_forward_value():
    y_true = np.array([0.0, 0.0, 1.0, 1.0])
    y_pred = np.array([0.9, 0.5, 0.2, 0.0])
    expected = np.mean((y_pred - y_true) ** 2)
    assert np.isclose(mse(y_true, y_pred), expected)


def test_mse_derivative_matches_numerical_gradient():
    y_true = np.array([0.0, 0.0, 1.0, 1.0])
    y_pred = np.array([0.9, 0.5, 0.2, 0.0])
    h = 1e-6

    analytic = mse_derivative(y_true, y_pred)
    numeric = np.zeros_like(y_pred)
    for i in range(len(y_pred)):
        bumped_up = y_pred.copy()
        bumped_up[i] += h
        bumped_down = y_pred.copy()
        bumped_down[i] -= h
        numeric[i] = (mse(y_true, bumped_up) - mse(y_true, bumped_down)) / (2 * h)

    assert np.allclose(analytic, numeric, atol=1e-4)


def test_binary_cross_entropy_forward_value():
    y_true = np.array([1.0, 0.0, 1.0])
    y_pred = np.array([0.9, 0.2, 0.8])
    expected = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    assert np.isclose(binary_cross_entropy(y_true, y_pred), expected)


def test_binary_cross_entropy_derivative_matches_numerical_gradient():
    y_true = np.array([1.0, 0.0, 1.0])
    y_pred = np.array([0.9, 0.2, 0.8])
    h = 1e-6

    analytic = binary_cross_entropy_derivative(y_true, y_pred)
    numeric = np.zeros_like(y_pred)
    for i in range(len(y_pred)):
        bumped_up = y_pred.copy()
        bumped_up[i] += h
        bumped_down = y_pred.copy()
        bumped_down[i] -= h
        numeric[i] = (binary_cross_entropy(y_true, bumped_up) - binary_cross_entropy(y_true, bumped_down)) / (2 * h)

    assert np.allclose(analytic, numeric, atol=1e-3)
