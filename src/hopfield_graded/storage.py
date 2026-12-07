"""Pattern storage (Hebbian outer-product rule) and helpers."""
import numpy as np


def random_patterns(num_patterns, n, rng=None):
    """Random +/-1 patterns, shape (num_patterns, n)."""
    rng = np.random.default_rng(rng)
    return rng.choice([-1.0, 1.0], size=(num_patterns, n))


def hebbian_weights(patterns, center=False):
    """T_ij = (1/N) sum_mu xi_i xi_j, symmetric with zero diagonal.

    center=True subtracts the per-unit mean over the stored patterns first
    (covariance rule). The plain rule (center=False) is the 1982 outer-product
    rule; centering removes the common component of correlated patterns such as
    MNIST images, whose background pixels are almost always -1.
    """
    patterns = np.asarray(patterns, dtype=float)
    n = patterns.shape[1]
    if center:
        patterns = patterns - patterns.mean(axis=0, keepdims=True)
    T = patterns.T @ patterns / n
    np.fill_diagonal(T, 0.0)
    return T


def corrupt(pattern, flip_fraction, rng=None):
    """Flip a given fraction of the entries of a +/-1 pattern."""
    rng = np.random.default_rng(rng)
    out = np.array(pattern, dtype=float)
    k = int(round(flip_fraction * out.size))
    idx = rng.choice(out.size, size=k, replace=False)
    out[idx] *= -1
    return out


def overlap(a, b):
    """Normalized overlap (1/N) a.b between sign vectors; 1 means identical."""
    a = np.sign(np.asarray(a, dtype=float))
    b = np.sign(np.asarray(b, dtype=float))
    return float(a @ b / a.size)
