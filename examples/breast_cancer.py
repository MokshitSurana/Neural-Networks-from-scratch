"""Binary classification on the scikit-learn breast cancer dataset.

Run from the repo root:

    python -m examples.breast_cancer
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nn import MLP, Adam

X, y = load_breast_cancer(return_X_y=True)
y = y.reshape(-1, 1).astype(float)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.20, random_state=0, stratify=y
)
sc = StandardScaler()
X_tr = sc.fit_transform(X_tr)
X_te = sc.transform(X_te)

net = MLP(
    layer_sizes=[30, 24, 16, 8, 1],
    hidden_activation="relu",
    output_activation="sigmoid",
    hidden_init="he",
    output_init="xavier",
    loss="bce",
    optimizer=Adam(lr=0.01),
    seed=0,
)
print(f"architecture: {net.layer_sizes}  ({len(net.layers)} weight layers)\n")

net.fit(
    X_tr,
    y_tr,
    epochs=200,
    validation_data=(X_te, y_te),
    verbose_every=40,
)

print(f"\nfinal test accuracy: {net.accuracy(X_te, y_te):.3f}")
