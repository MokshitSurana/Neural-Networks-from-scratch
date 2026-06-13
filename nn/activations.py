"""Activation functions.

Each activation is a small class with two methods:

- ``__call__(z)``:    the function itself, applied element-wise
- ``derivative(z)``:  its derivative with respect to z, used in backprop

All of them operate on the *pre-activation* z = a_prev @ W + b.
"""

import numpy as np


class ReLU:
    """max(0, z) — the default for hidden layers. Cheap, and its gradient
    doesn't saturate for positive inputs."""

    def __call__(self, z):
        return np.maximum(0.0, z)

    def derivative(self, z):
        return (z > 0).astype(z.dtype)


class LeakyReLU:
    """Like ReLU but with a small slope for z < 0, so negative units
    still receive a gradient and can't die permanently."""

    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def __call__(self, z):
        return np.where(z > 0, z, self.alpha * z)

    def derivative(self, z):
        return np.where(z > 0, 1.0, self.alpha)


class Tanh:
    """Zero-centered squashing to (-1, 1). Saturates at both ends, which
    is why deep nets moved to ReLU for hidden layers."""

    def __call__(self, z):
        return np.tanh(z)

    def derivative(self, z):
        t = np.tanh(z)
        return 1.0 - t * t


class Sigmoid:
    """Squashes to (0, 1) — used as the *output* activation for binary
    classification, paired with binary cross-entropy."""

    def __call__(self, z):
        return 1.0 / (1.0 + np.exp(-z))

    def derivative(self, z):
        s = self(z)
        return s * (1.0 - s)


class Linear:
    """Identity — the output activation for regression, paired with MSE."""

    def __call__(self, z):
        return z

    def derivative(self, z):
        return np.ones_like(z)


# String lookup so MLP(...) can take activation names as hyperparameters.
ACTIVATIONS = {
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "tanh": Tanh,
    "sigmoid": Sigmoid,
    "linear": Linear,
}


def get_activation(name_or_instance):
    """Accept either an activation instance or its registry name."""
    if isinstance(name_or_instance, str):
        try:
            return ACTIVATIONS[name_or_instance]()
        except KeyError:
            raise ValueError(
                f"Unknown activation '{name_or_instance}'. "
                f"Choose from {sorted(ACTIVATIONS)}."
            ) from None
    return name_or_instance
