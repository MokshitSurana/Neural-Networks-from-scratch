"""Optimizers.

Every optimizer implements ``update(params, grads)``, where params and
grads are parallel lists of arrays. Updates are in-place, so the network
just hands over references to its weights once per step.

The progression here is the story of modern optimization:

    SGD       follow the raw gradient
    Momentum  smooth the gradient over time (an exponential moving average)
    RMSProp   scale each parameter's step by its recent gradient magnitude
    Adam      do both, with bias correction for the early steps
"""

import numpy as np


class SGD:
    """Vanilla gradient descent: p -= lr * g."""

    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


class Momentum:
    """SGD with velocity: v = beta*v + g; p -= lr*v.

    The velocity accumulates consistent gradient directions and damps
    oscillating ones."""

    def __init__(self, lr=0.01, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.v = None

    def update(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.beta
            v += g
            p -= self.lr * v


class RMSProp:
    """Per-parameter adaptive step size: divide by the RMS of recent gradients.

    Parameters with large, noisy gradients get smaller steps; flat
    directions get relatively larger ones."""

    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self.s = None

    def update(self, params, grads):
        if self.s is None:
            self.s = [np.zeros_like(p) for p in params]
        for p, g, s in zip(params, grads, self.s):
            s *= self.beta
            s += (1 - self.beta) * g * g
            p -= self.lr * g / (np.sqrt(s) + self.eps)


class Adam:
    """Momentum + RMSProp + bias correction (Kingma & Ba, 2015).

    m tracks the mean of the gradients, v their uncentered variance.
    Both start at zero and are therefore biased toward zero early on;
    dividing by (1 - beta^t) corrects for that.
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def update(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

        self.t += 1
        b1, b2 = self.beta1, self.beta2

        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


OPTIMIZERS = {
    "sgd": SGD,
    "momentum": Momentum,
    "rmsprop": RMSProp,
    "adam": Adam,
}


def get_optimizer(name_or_instance):
    """Accept either an optimizer instance or its registry name."""
    if isinstance(name_or_instance, str):
        try:
            return OPTIMIZERS[name_or_instance]()
        except KeyError:
            raise ValueError(
                f"Unknown optimizer '{name_or_instance}'. "
                f"Choose from {sorted(OPTIMIZERS)}."
            ) from None
    return name_or_instance
