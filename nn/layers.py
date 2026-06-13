"""Layers.

A Dense (fully-connected) layer owns its weights and knows how to do two
things: push activations forward, and push gradients backward.

Forward, for input a_prev of shape (m, fan_in):

    z = a_prev @ W + b        # (m, fan_out)
    a = activation(z)

Backward, given delta = dL/dz for THIS layer:

    dW         = a_prev.T @ delta          # how the loss moves with W
    db         = sum over the batch of delta
    dL/da_prev = delta @ W.T               # passed to the layer below
"""

import numpy as np

from .activations import get_activation
from .initializers import get_initializer


class Dense:
    def __init__(self, fan_in, fan_out, activation="relu", init="he"):
        initializer = get_initializer(init)
        self.W = initializer(fan_in, fan_out)
        self.b = np.zeros((1, fan_out))
        self.activation = get_activation(activation)

        # Filled in during forward/backward.
        self.a_prev = None
        self.z = None
        self.dW = None
        self.db = None

    def forward(self, a_prev):
        """Compute a = activation(a_prev @ W + b), caching what backprop needs."""
        self.a_prev = a_prev
        self.z = a_prev @ self.W + self.b
        return self.activation(self.z)

    def backward(self, delta):
        """Given delta = dL/dz of this layer, store dW/db and return dL/da_prev."""
        self.dW = self.a_prev.T @ delta
        self.db = np.sum(delta, axis=0, keepdims=True)
        return delta @ self.W.T

    @property
    def params(self):
        return [self.W, self.b]

    @property
    def grads(self):
        return [self.dW, self.db]
