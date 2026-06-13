"""Numerical gradient check.

The one test a from-scratch implementation cannot skip: compare every
analytic gradient from backward() against a centered finite difference

    dL/dw  ~=  (L(w + h) - L(w - h)) / 2h

If backprop is correct, the relative error is tiny (~1e-8 in float64).
A sign error or a transposed matrix shows up immediately as ~1e0.

Run from the repo root:

    python -m tests.gradient_check
"""

import numpy as np

from nn import MLP

H = 1e-5
# Smooth nets land around 1e-8. Two effects keep some checks near 1e-6:
# ReLU-family kinks (a unit can cross z=0 between w-h and w+h), and the
# epsilon inside BCE's logs, which the analytic gradient ignores.
TOLERANCE = 1e-5


def relative_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-12))


def check(net, X, y, label):
    yhat = net.forward(X)
    net.backward(y, yhat)
    # Copy: the layers' grad buffers are overwritten by the loss evals below.
    analytic = [g.copy() for g in net.grads]

    worst = 0.0
    for param, grad in zip(net.params, analytic):
        numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            original = param[idx]

            param[idx] = original + H
            loss_plus = net.loss(y, net.forward(X))
            param[idx] = original - H
            loss_minus = net.loss(y, net.forward(X))
            param[idx] = original

            numeric[idx] = (loss_plus - loss_minus) / (2 * H)

        worst = max(worst, relative_error(grad, numeric))

    status = "PASS" if worst < TOLERANCE else "FAIL"
    print(f"{status}  {label:50s} max relative error {worst:.2e}")
    return worst < TOLERANCE


def main():
    np.random.seed(42)
    m, n_in = 12, 5
    results = []

    # Binary classification head: sigmoid + BCE.
    X = np.random.randn(m, n_in)
    y = (np.random.rand(m, 1) > 0.5).astype(float)
    for activation in ("relu", "leaky_relu", "tanh", "sigmoid"):
        net = MLP([n_in, 8, 6, 1], hidden_activation=activation, loss="bce", seed=1)
        results.append(check(net, X, y, f"bce + sigmoid out, {activation} hidden"))

    # Regression head: linear + MSE, including a multi-output net.
    y_reg = np.random.randn(m, 2)
    net = MLP(
        [n_in, 8, 2],
        hidden_activation="tanh",
        output_activation="linear",
        loss="mse",
        seed=1,
    )
    results.append(check(net, X, y_reg, "mse + linear out, tanh hidden (2 outputs)"))

    if not all(results):
        raise SystemExit(1)
    print("\nAll gradients match numerical differentiation.")


if __name__ == "__main__":
    main()
