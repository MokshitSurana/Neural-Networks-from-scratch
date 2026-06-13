"""The MLP: a stack of Dense layers plus a training loop.

Forward pass: each layer feeds the next.

Backward pass: the loss provides dL/dz for the output layer (with the
output activation folded in — see losses.py). Each layer then computes
its own weight gradients and hands dL/da_prev to the layer below, where
the chain rule picks up that layer's activation derivative:

    dL/dz_prev = dL/da_prev * activation'(z_prev)
"""

import numpy as np

from .layers import Dense
from .losses import get_loss
from .optimizers import get_optimizer


class MLP:
    """A multi-layer perceptron in pure NumPy.

    Every knob is a constructor argument:

    layer_sizes        e.g. [30, 24, 16, 8, 1]
    hidden_activation  "relu" | "leaky_relu" | "tanh" | "sigmoid" | instance
    output_activation  "sigmoid" (binary classification) | "linear" (regression)
    hidden_init        "he" | "xavier" | "normal" | callable
    output_init        same options; defaults to "xavier"
    loss               "bce" | "mse" | instance (must pair with output_activation)
    optimizer          "sgd" | "momentum" | "rmsprop" | "adam" | instance
    seed               int for reproducible weights
    """

    def __init__(
        self,
        layer_sizes,
        hidden_activation="relu",
        output_activation="sigmoid",
        hidden_init="he",
        output_init="xavier",
        loss="bce",
        optimizer="adam",
        seed=None,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.layer_sizes = list(layer_sizes)
        self.loss = get_loss(loss)
        self.optimizer = get_optimizer(optimizer)

        self.layers = []
        last = len(layer_sizes) - 2  # index of the output layer
        for l in range(len(layer_sizes) - 1):
            is_output = l == last
            self.layers.append(
                Dense(
                    layer_sizes[l],
                    layer_sizes[l + 1],
                    activation=output_activation if is_output else hidden_activation,
                    init=output_init if is_output else hidden_init,
                )
            )

    # ------------------------------------------------------------- forward

    def forward(self, X):
        a = X
        for layer in self.layers:
            a = layer.forward(a)
        return a

    def predict(self, X):
        """Class predictions for binary classification."""
        return (self.forward(X) > 0.5).astype(float)

    # ------------------------------------------------------------ backward

    def backward(self, y, yhat):
        """Populate every layer's dW/db. Assumes forward() was just called."""
        delta = self.loss.output_delta(y, yhat)  # dL/dz of the output layer
        for i in reversed(range(len(self.layers))):
            da_prev = self.layers[i].backward(delta)
            if i > 0:
                prev = self.layers[i - 1]
                delta = da_prev * prev.activation.derivative(prev.z)

    # ------------------------------------------------------------ training

    @property
    def params(self):
        return [p for layer in self.layers for p in layer.params]

    @property
    def grads(self):
        return [g for layer in self.layers for g in layer.grads]

    def train_step(self, X, y):
        """One forward/backward/update on a batch. Returns the batch loss."""
        yhat = self.forward(X)
        loss = self.loss(y, yhat)
        self.backward(y, yhat)
        self.optimizer.update(self.params, self.grads)
        return loss

    def fit(
        self,
        X,
        y,
        epochs=100,
        batch_size=None,
        validation_data=None,
        verbose_every=None,
    ):
        """Train and return a history dict.

        batch_size=None trains full-batch; otherwise the data is shuffled
        each epoch and split into mini-batches.
        """
        m = X.shape[0]
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(epochs):
            if batch_size is None:
                epoch_loss = self.train_step(X, y)
            else:
                order = np.random.permutation(m)
                losses = []
                for start in range(0, m, batch_size):
                    idx = order[start : start + batch_size]
                    losses.append(self.train_step(X[idx], y[idx]))
                epoch_loss = float(np.mean(losses))

            history["train_loss"].append(epoch_loss)

            if validation_data is not None:
                X_val, y_val = validation_data
                val_loss = self.loss(y_val, self.forward(X_val))
                history["val_loss"].append(val_loss)

            if verbose_every and (epoch % verbose_every == 0 or epoch == epochs - 1):
                msg = f"epoch {epoch:4d}   train {epoch_loss:.4f}"
                if validation_data is not None:
                    msg += f"   val {history['val_loss'][-1]:.4f}"
                print(msg)

        return history

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))
