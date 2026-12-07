import numpy as np
from hopfield_graded import binarize, hebbian_weights, load_mnist


def test_binarize():
    x = np.array([[0, 127, 128, 255]])
    assert np.array_equal(binarize(x), np.array([[-1.0, -1.0, 1.0, 1.0]]))


def test_load_npz_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "m.npz"
    np.savez(path, x_train=rng.integers(0, 255, (20, 28, 28), dtype=np.uint8),
             y_train=rng.integers(0, 10, 20), x_test=rng.integers(0, 255, (5, 28, 28), dtype=np.uint8),
             y_test=rng.integers(0, 10, 5))
    xtr, ytr, xte, yte = load_mnist("npz", str(path))
    assert xtr.shape == (20, 784) and xte.shape == (5, 784) and len(ytr) == 20 and len(yte) == 5


def test_centered_hebbian_symmetric_zero_diagonal():
    rng = np.random.default_rng(1)
    P = np.where(rng.random((6, 50)) < 0.2, 1.0, -1.0)  # biased patterns
    T = hebbian_weights(P, center=True)
    assert np.allclose(T, T.T) and np.allclose(np.diag(T), 0.0)
    # centering removes the uniform component: row sums are much smaller than for the plain rule
    assert np.abs(T.sum(axis=1)).mean() < np.abs(hebbian_weights(P).sum(axis=1)).mean()
