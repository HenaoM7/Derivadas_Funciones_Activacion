import numpy as np

from src.activations import ACTIVATIONS, relu, sigmoid, step, tanh
from src.numerical_diff import validate_derivative

X = np.linspace(-8, 8, 500)


def test_sigmoid_known_points():
    assert np.isclose(sigmoid(0.0), 0.5)
    assert sigmoid(50.0) > 0.999
    assert sigmoid(-50.0) < 0.001


def test_relu_known_points():
    assert relu(-3.0) == 0.0
    assert relu(3.0) == 3.0
    assert relu(0.0) == 0.0


def test_tanh_known_points():
    assert np.isclose(tanh(0.0), 0.0)
    assert tanh(10.0) > 0.999


def test_step_known_points():
    assert step(np.array([-1.0]))[0] == 0.0
    assert step(np.array([1.0]))[0] == 1.0


def test_sigmoid_derivative_matches_numerical():
    passed, error = validate_derivative(sigmoid, ACTIVATIONS["sigmoid"][1], X, tol=1e-6)
    assert passed, f"sigmoid derivative mismatch: max error {error}"


def test_tanh_derivative_matches_numerical():
    passed, error = validate_derivative(tanh, ACTIVATIONS["tanh"][1], X, tol=1e-6)
    assert passed, f"tanh derivative mismatch: max error {error}"


def test_relu_derivative_matches_numerical_away_from_kink():
    # ReLU is non-differentiable at x = 0; validate everywhere except a small neighborhood
    # around the kink, which is a documented limitation rather than a bug.
    x_away_from_kink = X[np.abs(X) > 0.01]
    passed, error = validate_derivative(relu, ACTIVATIONS["relu"][1], x_away_from_kink, tol=1e-6)
    assert passed, f"relu derivative mismatch away from kink: max error {error}"


def test_step_derivative_matches_numerical_away_from_discontinuity():
    # The step function's true derivative is a Dirac delta at x = 0; away from that point
    # both the analytic (0) and numerical derivative agree.
    x_away_from_discontinuity = X[np.abs(X) > 0.01]
    passed, error = validate_derivative(step, ACTIVATIONS["step"][1], x_away_from_discontinuity, tol=1e-6)
    assert passed, f"step derivative mismatch away from discontinuity: max error {error}"
