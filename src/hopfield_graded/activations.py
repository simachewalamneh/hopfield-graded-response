"""Sigmoid input-output relations g(u) with asymptotes -1 and +1 (paper Fig. 1).

Each class provides g, its inverse g^-1 (Fig. 1c) and the integral of g^-1
from 0 to V (Fig. 1d), which is the second term of the energy (Eqs. 7, 11, 14).
"""
import numpy as np

_EPS = 1e-12


class TanhActivation:
    """g(u) = tanh(u)."""
    name = "tanh"

    def g(self, u):
        return np.tanh(u)

    def ginv(self, v):
        v = np.clip(v, -1 + _EPS, 1 - _EPS)
        return np.arctanh(v)

    def int_ginv(self, v):
        v = np.clip(v, -1 + _EPS, 1 - _EPS)
        return v * np.arctanh(v) + 0.5 * np.log(1.0 - v ** 2)

    def int_ginv_from_arg(self, x):
        """Same integral, evaluated from x = g^-1(V) (stable when V is near +-1)."""
        ax = np.abs(x)
        logcosh = ax + np.log1p(np.exp(-2.0 * ax)) - np.log(2.0)
        return np.tanh(x) * x - logcosh


class ArcTanActivation:
    """g(u) = (2/pi) arctan(pi u / 2), the form used for the paper's Fig. 3."""
    name = "arctan"

    def g(self, u):
        return (2.0 / np.pi) * np.arctan(np.pi * u / 2.0)

    def ginv(self, v):
        v = np.clip(v, -1 + _EPS, 1 - _EPS)
        return (2.0 / np.pi) * np.tan(np.pi * v / 2.0)

    def int_ginv(self, v):
        v = np.clip(v, -1 + _EPS, 1 - _EPS)
        return -(4.0 / np.pi ** 2) * np.log(np.cos(np.pi * v / 2.0))

    def int_ginv_from_arg(self, x):
        """Same integral, evaluated from x = g^-1 argument (u times gain)."""
        z = np.pi * x / 2.0
        return (2.0 / np.pi ** 2) * np.log1p(z ** 2)
