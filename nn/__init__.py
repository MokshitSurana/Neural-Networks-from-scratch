"""Neural networks from scratch, in pure NumPy.

Each module owns one concept:

    activations.py   ReLU, LeakyReLU, Tanh, Sigmoid, Linear
    initializers.py  He, Xavier, plain normal
    losses.py        binary cross-entropy, MSE
    layers.py        Dense (forward + backward)
    optimizers.py    SGD, Momentum, RMSProp, Adam
    network.py       the MLP and its training loop
"""

from .activations import ACTIVATIONS, LeakyReLU, Linear, ReLU, Sigmoid, Tanh
from .initializers import INITIALIZERS, he, normal, xavier
from .layers import Dense
from .losses import LOSSES, MSE, BinaryCrossEntropy
from .network import MLP
from .optimizers import OPTIMIZERS, SGD, Adam, Momentum, RMSProp

__all__ = [
    "MLP",
    "Dense",
    "ReLU",
    "LeakyReLU",
    "Tanh",
    "Sigmoid",
    "Linear",
    "BinaryCrossEntropy",
    "MSE",
    "SGD",
    "Momentum",
    "RMSProp",
    "Adam",
    "he",
    "xavier",
    "normal",
    "ACTIVATIONS",
    "INITIALIZERS",
    "LOSSES",
    "OPTIMIZERS",
]
