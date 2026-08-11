"""
Reproducible end-to-end run of the case study:

1. For each activation function, validate its analytic derivative against an independent
   central-difference numerical derivative and save a comparison plot.
2. Run the loss-function demo (MSE, binary cross-entropy) on example arrays.
3. Run the tensor shape/reshape demonstrations.

Usage:
    python scripts/run_analysis.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.activations import ACTIVATIONS
from src.losses import binary_cross_entropy, mse
from src.numerical_diff import numerical_derivative, validate_derivative
from src.tensors import (
    describe,
    matrix_example,
    rank3_tensor_example,
    reshape_and_transpose_example,
    scalar_example,
    vector_example,
)
from src.visualization import plot_function_and_derivative

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "figures")

# ReLU and step are non-differentiable at x = 0; excluding a small neighborhood around the
# kink/discontinuity isolates that known, documented limitation from genuine bugs elsewhere.
NON_SMOOTH = {"relu", "step"}


def run_activation_validation():
    x_full = np.linspace(-8, 8, 500)
    x_smooth_only = x_full[np.abs(x_full) > 0.01]

    print("\n=== Activation Function Derivative Validation ===")
    print(f"{'function':<10} {'domain':<12} {'max_abs_error':>15} {'status':>8}")

    results = []
    for name, (f, f_prime) in ACTIVATIONS.items():
        x = x_smooth_only if name in NON_SMOOTH else x_full
        domain_label = "|x|>0.01" if name in NON_SMOOTH else "full"
        passed, error = validate_derivative(f, f_prime, x, tol=1e-4)
        status = "PASS" if passed else "FAIL"
        print(f"{name:<10} {domain_label:<12} {error:>15.3e} {status:>8}")
        results.append({"name": name, "error": error, "passed": passed})

        plot_function_and_derivative(
            x_full,
            f(x_full),
            f_prime(x_full),
            numerical_derivative(f, x_full),
            title=f"{name}(x) and its derivative",
            save_path=os.path.join(FIGURES_DIR, f"{name}.png"),
        )

    return results


def run_loss_demo():
    print("\n=== Loss Function Demo ===")
    y_true = np.array([0.0, 0.0, 1.0, 1.0])
    y_pred = np.array([0.9, 0.5, 0.2, 0.0])
    print(f"MSE(y_true={y_true.tolist()}, y_pred={y_pred.tolist()}) = {mse(y_true, y_pred):.6f}")

    y_true_bce = np.array([1.0, 0.0, 1.0])
    y_pred_bce = np.array([0.9, 0.2, 0.8])
    print(
        f"BinaryCrossEntropy(y_true={y_true_bce.tolist()}, y_pred={y_pred_bce.tolist()}) "
        f"= {binary_cross_entropy(y_true_bce, y_pred_bce):.6f}"
    )


def run_tensor_demo():
    print("\n=== Tensor Shape Demo ===")
    for label, array in [
        ("scalar", scalar_example()),
        ("vector", vector_example()),
        ("matrix", matrix_example()),
        ("rank-3 tensor", rank3_tensor_example()),
    ]:
        shape, ndim = describe(array)
        print(f"{label:<15} shape={shape} ndim={ndim}")

    reshaped = reshape_and_transpose_example()
    print(
        f"{'reshape demo':<15} original={reshaped['original'].shape} "
        f"-> reshaped_8x1={reshaped['reshaped_8x1'].shape}, "
        f"reshaped_2x4={reshaped['reshaped_2x4'].shape}, "
        f"transposed={reshaped['transposed'].shape}"
    )


def main():
    results = run_activation_validation()
    run_loss_demo()
    run_tensor_demo()

    if not all(r["passed"] for r in results):
        print("\nOne or more activation derivative validations FAILED.")
        sys.exit(1)

    print(f"\nAll validations passed. Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
