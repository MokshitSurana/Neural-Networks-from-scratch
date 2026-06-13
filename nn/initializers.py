"""Weight initialization schemes.

Each initializer returns a (fan_in, fan_out) weight matrix. The right
scale matters: too large and activations explode, too small and the
signal (and its gradient) vanishes layer by layer.

Biases are always initialized to zero — there is no symmetry to break.
"""

import numpy as np


def he(fan_in, fan_out):
    """N(0, 2/fan_in) — the standard choice for ReLU layers.

    ReLU zeroes half its inputs, so the factor of 2 keeps the output
    variance equal to the input variance (Kaiming He et al., 2015).
    """
    return np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)


def xavier(fan_in, fan_out):
    """N(0, 1/fan_in) — suited to symmetric activations like tanh and
    sigmoid (Glorot & Bengio, 2010). A good choice for output layers."""
    return np.random.randn(fan_in, fan_out) * np.sqrt(1.0 / fan_in)


def normal(fan_in, fan_out, std=0.01):
    """Plain N(0, std). Mostly useful to demonstrate *why* the scaled
    schemes above exist."""
    return np.random.randn(fan_in, fan_out) * std


INITIALIZERS = {
    "he": he,
    "xavier": xavier,
    "normal": normal,
}


def get_initializer(name_or_fn):
    """Accept either an initializer function or its registry name."""
    if isinstance(name_or_fn, str):
        try:
            return INITIALIZERS[name_or_fn]
        except KeyError:
            raise ValueError(
                f"Unknown initializer '{name_or_fn}'. "
                f"Choose from {sorted(INITIALIZERS)}."
            ) from None
    return name_or_fn
