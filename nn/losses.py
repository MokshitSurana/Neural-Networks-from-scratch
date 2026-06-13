"""Loss functions.

Each loss provides:

- ``__call__(y, yhat)``:     the scalar loss
- ``output_delta(y, yhat)``: dL/dz of the *output layer*, with the output
  activation's derivative already folded in (and averaged over the batch)

Folding the output activation into the loss gradient is the classic
trick: sigmoid + binary cross-entropy (and softmax + cross-entropy)
simplify to the same clean expression, (yhat - y) / m. Each loss
therefore pairs with a specific output activation:

    BinaryCrossEntropy  <->  sigmoid
    MSE                 <->  linear
"""

import numpy as np


class BinaryCrossEntropy:
    """-mean(y log yhat + (1-y) log(1-yhat)). Pairs with sigmoid output."""

    eps = 1e-9  # keeps log() finite when yhat hits exactly 0 or 1

    def __call__(self, y, yhat):
        return -np.mean(
            y * np.log(yhat + self.eps) + (1 - y) * np.log(1 - yhat + self.eps)
        )

    def output_delta(self, y, yhat):
        # d(BCE)/d(yhat) * d(sigmoid)/dz collapses to (yhat - y).
        return (yhat - y) / y.shape[0]


class MSE:
    """mean((yhat - y)^2). Pairs with a linear output for regression."""

    def __call__(self, y, yhat):
        return np.mean((yhat - y) ** 2)

    def output_delta(self, y, yhat):
        return 2.0 * (yhat - y) / y.size


LOSSES = {
    "bce": BinaryCrossEntropy,
    "mse": MSE,
}


def get_loss(name_or_instance):
    """Accept either a loss instance or its registry name."""
    if isinstance(name_or_instance, str):
        try:
            return LOSSES[name_or_instance]()
        except KeyError:
            raise ValueError(
                f"Unknown loss '{name_or_instance}'. Choose from {sorted(LOSSES)}."
            ) from None
    return name_or_instance
