# Activation Function Calculus — Derivative Validation Case Study

**A Henao Intelligence technical case study demonstrating rigorous validation of the calculus
underlying neural-network training.**

---

## Executive Summary

Every neural network is trained by gradient descent, which depends entirely on correctly computed
derivatives of activation and loss functions. When a team implements a custom activation or loss
function — which happens routinely in specialized ML work (novel architectures, research
reproductions, hardware-constrained models) — an incorrect derivative does not throw an error. It
silently produces a network that trains slowly, plateaus, or diverges, and the root cause is very
difficult to trace back to a one-line calculus mistake.

This project demonstrates a concrete, reproducible engineering practice for catching that class of
bug automatically: **every analytic derivative is cross-validated against an independent numerical
(finite-difference) derivative in an automated test suite**, rather than trusted by inspection. It
is a small, self-contained illustration of a discipline Henao Intelligence applies to any project
involving custom-built ML components.

## Business Context

Teams that build custom neural-network components (activation functions, loss functions, custom
layers) need confidence that the math is correct *before* it reaches an expensive training run.
Bugs in gradient computation are among the hardest classes of ML bugs to detect, because the model
still runs — it just learns badly. Automated derivative validation closes that gap early, in
seconds, on a laptop, before any GPU time is spent.

## Business Problem

Manually verifying calculus by inspection does not scale and does not get re-checked after a
refactor. A lightweight, automated way to verify "does this analytic derivative actually match the
function it claims to differentiate?" is a reusable capability, not a one-off exercise.

## Objectives

**Business objective** — demonstrate a repeatable method for de-risking custom ML component
development before it reaches training.

**Analytical objective** — quantify agreement between analytic and numerical derivatives for a
representative set of activation and loss functions, including known edge cases (non-smooth
points).

**Technical objective** — implement the functions, their derivatives, an independent numerical
differentiation utility, and an automated test suite that fails loudly on disagreement.

## Data Landscape

**No external or business data is used.** All inputs are synthetically generated numeric domains
(`numpy.linspace` grids) and small illustrative arrays for the loss-function demo. This is a
mathematical/engineering validation exercise, not a data analytics project — the "Data Audit"
finding of this review is that data quality, sourcing, and bias questions are not applicable here.

## Architecture — IMPLEMENTED

This project intentionally does **not** use a generic ingestion → warehouse → BI pipeline: there is
no external data source to ingest, so that architecture would be unjustified complexity. The
architecture that actually exists is:

```
Mathematical Definition
   (activation / loss function, src/activations.py, src/losses.py)
        ↓
Analytic Derivative
   (closed-form, same modules)
        ↓
Independent Numerical Derivative
   (central-difference finite differencing, src/numerical_diff.py)
        ↓
Automated Cross-Validation
   (tests/, tolerance-based pass/fail)
        ↓
Visualization
   (src/visualization.py → output/figures/*.png)
        ↓
Engineering Insight
   (README "Key Findings" — where analytic and numerical derivatives agree, and where they
    diverge for well-understood mathematical reasons)
```

## Methodology

1. **Analytic derivation** — each activation/loss function has a closed-form derivative
   implemented directly in `src/`.
2. **Numerical cross-validation** — `src/numerical_diff.py` implements a **central-difference**
   approximation, `f'(x) ≈ (f(x+h) − f(x−h)) / (2h)`, which converges faster (O(h²) error) than the
   one-sided forward difference used in the original exploratory scripts (O(h) error).
3. **Automated testing** — `tests/` asserts that analytic and numerical derivatives agree within a
   `1e-4` tolerance across a 500-point grid for every activation function, and that loss-function
   derivatives agree with a numerically estimated gradient.
4. **Known non-smooth points are isolated, not hidden** — ReLU and the step function are not
   differentiable at `x = 0`. Rather than let that single point mask real bugs elsewhere, validation
   for those two functions explicitly excludes a `|x| ≤ 0.01` neighborhood around the kink/
   discontinuity, and this exclusion is documented, not silent.

## Key Findings — Observed Results

Produced by running `python scripts/run_analysis.py` on this machine (Python 3.12, NumPy 2.1.3):

| Function | Validated domain | Max abs. error (analytic vs. numerical) | Result |
|---|---|---|---|
| sigmoid | full grid | 1.409e-10 | PASS |
| tanh | full grid | 6.375e-11 | PASS |
| relu | `\|x\| > 0.01` | 3.043e-10 | PASS |
| step | `\|x\| > 0.01` | 0.000e+00 | PASS |

All 20 automated tests pass (`pytest -q`). Away from non-smooth points, every analytic derivative
matches its independent numerical estimate to within floating-point precision — the closed-form
derivatives in `src/activations.py` and `src/losses.py` are verified correct, not merely assumed
correct.

While implementing this validation, the audit also found and fixed a real bug in the original
exploratory code: `mse(..., derivate=True)` returned `y_hat - y`, omitting the `2/N` factor of the
true MSE gradient. The corrected version in `src/losses.py` is verified against a numerically
estimated gradient in `tests/test_losses.py`.

## Limitations

- **ReLU and step are mathematically non-differentiable at `x = 0`.** ReLU's derivative there is
  implemented using the standard sub-gradient convention (0), matching PyTorch/TensorFlow. The
  step function's true derivative at 0 is a Dirac delta (infinite, zero-width) and cannot be
  represented as a finite array; this implementation returns 0 there, which is a known,
  documented approximation, not a defect.
- **Finite-difference validation has its own precision floor.** The step size `h = 1e-6` was chosen
  to balance truncation error against floating-point cancellation error; it is not exact at
  arbitrary precision.
- **No production training loop is included.** This project validates the derivative *building
  blocks*, not a full model-training pipeline.

## Production Evolution — PROPOSED (not implemented)

For teams building custom layers inside a deep-learning framework, the natural next step is to wire
this same validate-analytic-against-numerical pattern into CI using the framework's own autograd
engine (e.g. `torch.autograd.gradcheck`) as an additional cross-check, and to run it automatically
on every pull request that touches a custom layer. This is a recommended extension, not something
implemented in this repository, and no such framework dependency has been added here.

## Technology Stack

- **NumPy** — numeric arrays and vectorized math
- **Matplotlib** (headless `Agg` backend) — figure generation
- **pytest** — automated test suite

No deep-learning framework dependency is required. The original exploratory code imported
`tensorflow` solely to compute one binary cross-entropy value; that has been replaced with a small,
numerically stable native implementation (`src/losses.py`), removing an unjustified heavy
dependency for a one-line computation.

## Project Structure

```
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── activations.py        # sigmoid, relu, tanh, step + analytic derivatives
│   ├── losses.py              # mse, binary_cross_entropy + analytic derivatives
│   ├── numerical_diff.py      # central-difference derivative + validation helper
│   ├── tensors.py             # tensor shape/reshape demonstrations
│   └── visualization.py       # shared plotting helper
├── tests/                     # pytest suite validating every module above
├── scripts/
│   └── run_analysis.py        # reproducible end-to-end run (validation table + figures)
├── output/figures/            # generated PNGs (gitignored, created by run_analysis.py)
└── legacy/                    # original exploratory scripts, preserved as-is for reference
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Usage

```bash
python scripts/run_analysis.py
```

Prints the derivative-validation table and the loss/tensor demos to the console, and writes one
comparison plot per activation function to `output/figures/`.

## Testing

```bash
pytest -q
```

20 tests covering: known-value checks for each activation, analytic-vs-numerical derivative
agreement for every activation and loss function, finite-difference correctness against functions
with known derivatives, and tensor shape/reshape assertions.

## Reproducibility

Every number in the "Key Findings" table above comes directly from running
`python scripts/run_analysis.py`; there are no manually entered or estimated figures. Re-running it
on any machine with the pinned dependency versions will reproduce the same pass/fail results (exact
error magnitudes may vary at the floating-point noise level across platforms).

## Case Study Classification

| Component | Status |
|---|---|
| Analytic derivatives (`src/activations.py`, `src/losses.py`) | **IMPLEMENTED** |
| Numerical cross-validation (`src/numerical_diff.py`) | **IMPLEMENTED** |
| Automated test suite (`tests/`) | **IMPLEMENTED** |
| Reproducible run script + saved figures (`scripts/run_analysis.py`) | **IMPLEMENTED** |
| CI-integrated autograd gradient checking | **PROPOSED** — see "Production Evolution" |

## Henao Intelligence

This case study demonstrates Henao Intelligence's approach to ML engineering rigor: validate the
math before it trains, make every result reproducible, and be explicit about what is implemented
versus proposed. No business metric on this page is invented — every number is either a directly
observed test/script output or explicitly labeled as a proposed future extension.
