# Neural Networks from Scratch

A neural network library in pure NumPy — no autograd, no frameworks. Every
forward pass, every gradient, and every optimizer update is written out by
hand, and every analytic gradient is verified against numerical
differentiation.

The goal is not to compete with PyTorch. It is to understand exactly what
PyTorch is doing.

## Structure

One module per concept, so each piece can be read (and swapped) in isolation:

```
nn/
├── activations.py    ReLU · LeakyReLU · Tanh · Sigmoid · Linear
├── initializers.py   He · Xavier · plain normal
├── losses.py         binary cross-entropy · MSE
├── layers.py         Dense — the forward and backward pass
├── optimizers.py     SGD · Momentum · RMSProp · Adam
└── network.py        the MLP and its training loop
```

## Quickstart

Every hyperparameter is a constructor argument:

```python
from nn import MLP, Adam

net = MLP(
    layer_sizes=[30, 24, 16, 8, 1],
    hidden_activation="relu",      # relu | leaky_relu | tanh | sigmoid
    output_activation="sigmoid",   # sigmoid (classification) | linear (regression)
    hidden_init="he",              # he | xavier | normal
    output_init="xavier",
    loss="bce",                    # bce | mse
    optimizer=Adam(lr=0.01),       # SGD | Momentum | RMSProp | Adam, or a name
    seed=0,
)

history = net.fit(X_train, y_train, epochs=200, validation_data=(X_test, y_test))
print(net.accuracy(X_test, y_test))
```

## Example: breast cancer classification

```
python -m examples.breast_cancer
```

A [30, 24, 16, 8, 1] network with ReLU hidden layers, He initialization, and
Adam (lr=0.01) on the scikit-learn breast cancer dataset:

```
epoch    0   train 1.0789   val 0.7562
epoch   40   train 0.0309   val 0.1882
epoch   80   train 0.0075   val 0.3477
epoch  120   train 0.0030   val 0.4346
epoch  160   train 0.0021   val 0.4903
epoch  199   train 0.0019   val 0.5156

final test accuracy: 0.956
```

Note the validation loss climbing while the train loss goes to zero — a
textbook overfitting curve, left here deliberately. Regularization (dropout,
early stopping) is on the roadmap, and this curve is the motivation.

## Verifying the math

```
python -m tests.gradient_check
```

Backprop is checked against centered finite differences for every parameter
of several architectures (both heads, four hidden activations):

```
PASS  bce + sigmoid out, relu hidden                     max relative error 5.23e-08
PASS  bce + sigmoid out, leaky_relu hidden               max relative error 1.71e-06
PASS  bce + sigmoid out, tanh hidden                     max relative error 5.41e-09
PASS  bce + sigmoid out, sigmoid hidden                  max relative error 1.23e-06
PASS  mse + linear out, tanh hidden (2 outputs)          max relative error 6.23e-09
```

## Roadmap

- [ ] Softmax + categorical cross-entropy (multiclass)
- [ ] Dropout
- [ ] Batch normalization
- [ ] Learning-rate schedules
- [ ] CNNs
- [ ] RNNs / LSTMs

## Setup

```
pip install -r requirements.txt
```

NumPy is the only library dependency; scikit-learn is used by the example for
data loading and preprocessing.
