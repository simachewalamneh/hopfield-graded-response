"""MNIST loading and binarization (no download is attempted unless asked).

Sources tried in order for source="auto":
  1. npz   : a Keras-format file with x_train, y_train, x_test, y_test
             (default path data/mnist.npz)
  2. openml: sklearn.datasets.fetch_openml("mnist_784")
  3. torchvision: torchvision.datasets.MNIST
"""
import os

import numpy as np


def _from_npz(path):
    d = np.load(path)
    return (d["x_train"].reshape(-1, 784).astype(np.uint8), d["y_train"].astype(int),
            d["x_test"].reshape(-1, 784).astype(np.uint8), d["y_test"].astype(int))


def _from_openml(data_dir):
    from sklearn.datasets import fetch_openml
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, data_home=data_dir,
                        return_X_y=True)
    X = X.astype(np.uint8)
    y = y.astype(int)
    return X[:60000], y[:60000], X[60000:], y[60000:]


def _from_torchvision(data_dir):
    from torchvision import datasets
    tr = datasets.MNIST(data_dir, train=True, download=True)
    te = datasets.MNIST(data_dir, train=False, download=True)
    return (tr.data.numpy().reshape(-1, 784).astype(np.uint8), tr.targets.numpy().astype(int),
            te.data.numpy().reshape(-1, 784).astype(np.uint8), te.targets.numpy().astype(int))


def load_mnist(source="auto", npz_path=None, data_dir="data"):
    """Return x_train, y_train, x_test, y_test (images uint8, shape (n, 784))."""
    order = ["npz", "openml", "torchvision"] if source == "auto" else [source]
    errors = []
    for s in order:
        try:
            if s == "npz":
                return _from_npz(npz_path or os.path.join(data_dir, "mnist.npz"))
            if s == "openml":
                return _from_openml(data_dir)
            if s == "torchvision":
                return _from_torchvision(data_dir)
            raise ValueError(f"unknown source {s!r}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"  {s}: {type(e).__name__}: {e}")
    raise RuntimeError("Could not load MNIST. Tried:\n" + "\n".join(errors) +
                       "\nPlace a Keras-format mnist.npz at data/mnist.npz, or install "
                       "scikit-learn or torchvision.")


def binarize(x, threshold=127):
    """Pixels above threshold -> +1, otherwise -1 (float array, same leading shape)."""
    return np.where(np.asarray(x) > threshold, 1.0, -1.0)
