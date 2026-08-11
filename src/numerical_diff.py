"""Finite-difference numerical differentiation, used to independently validate analytic derivatives."""

import numpy as np


def numerical_derivative(f, x, h=1e-6):
    """
    Central-difference approximation of f'(x): (f(x+h) - f(x-h)) / (2h).

    Central differencing is used instead of the one-sided forward difference because its
    truncation error is O(h^2) rather than O(h), giving materially closer agreement with
    the analytic derivative for the same step size.
    """
    x = np.asarray(x, dtype=float)
    return (f(x + h) - f(x - h)) / (2.0 * h)


def max_abs_error(analytic_values, numeric_values):
    return float(np.max(np.abs(np.asarray(analytic_values) - np.asarray(numeric_values))))


def validate_derivative(f, f_prime, x, tol=1e-4, h=1e-6):
    """
    Compare an analytic derivative against a central-difference numerical derivative over
    the same domain `x`. Returns (passed, max_abs_error).
    """
    analytic = f_prime(x)
    numeric = numerical_derivative(f, x, h=h)
    error = max_abs_error(analytic, numeric)
    return error <= tol, error
