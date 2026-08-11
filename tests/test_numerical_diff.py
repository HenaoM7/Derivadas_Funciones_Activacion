import numpy as np

from src.numerical_diff import max_abs_error, numerical_derivative, validate_derivative


def test_numerical_derivative_of_square_matches_2x():
    x = np.linspace(-5, 5, 200)
    f = lambda v: v ** 2
    f_prime = lambda v: 2 * v

    numeric = numerical_derivative(f, x)
    assert max_abs_error(f_prime(x), numeric) < 1e-4


def test_numerical_derivative_of_sin_matches_cos():
    x = np.linspace(-np.pi, np.pi, 200)
    numeric = numerical_derivative(np.sin, x)
    assert max_abs_error(np.cos(x), numeric) < 1e-4


def test_validate_derivative_flags_incorrect_derivative():
    x = np.linspace(-5, 5, 50)
    f = lambda v: v ** 2
    wrong_derivative = lambda v: 3 * v  # deliberately incorrect (should be 2v)

    passed, error = validate_derivative(f, wrong_derivative, x, tol=1e-4)
    assert not passed
    assert error > 1e-4
