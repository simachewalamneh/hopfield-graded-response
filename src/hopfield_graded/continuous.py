"""Continuous deterministic graded-response model, Eqs. 5-14."""
import numpy as np

from .activations import TanhActivation


class ContinuousHopfield:
    """C_i du_i/dt = sum_j T_ij V_j - u_i/R_i + I_i,   V_i = g(gain * u_i).

    gain is the scaling parameter lambda of Eq. 13. T must be symmetric for
    the Lyapunov property (Eqs. 8-10). Self-connections T_ii are allowed here,
    as in the paper's continuous case.
    """

    def __init__(self, T, I=None, gain=1.0, C=1.0, R=1.0, activation=None):
        self.T = np.asarray(T, dtype=float)
        self.n = self.T.shape[0]
        self.I = np.zeros(self.n) if I is None else np.asarray(I, dtype=float)
        self.gain = float(gain)
        self.C = np.broadcast_to(np.asarray(C, dtype=float), (self.n,)).copy()
        self.R = np.broadcast_to(np.asarray(R, dtype=float), (self.n,)).copy()
        self.act = activation if activation is not None else TanhActivation()

    # ---- state maps -------------------------------------------------
    def output(self, u):
        """V = g(lambda u)."""
        return self.act.g(self.gain * np.asarray(u, dtype=float))

    def input_from_output(self, V):
        """u = (1/lambda) g^-1(V) (Eq. 13)."""
        return self.act.ginv(np.asarray(V, dtype=float)) / self.gain

    # ---- dynamics ---------------------------------------------------
    def du_dt(self, u):
        """Eq. 5."""
        V = self.output(u)
        return (self.T @ V - u / self.R + self.I) / self.C

    def step(self, u, dt):
        """One RK4 step of Eq. 5."""
        k1 = self.du_dt(u)
        k2 = self.du_dt(u + 0.5 * dt * k1)
        k3 = self.du_dt(u + 0.5 * dt * k2)
        k4 = self.du_dt(u + dt * k3)
        return u + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    def energy(self, V):
        """Eq. 7 with the 1/lambda scaling of Eq. 14:

        E = -1/2 V.T.V + (1/lambda) sum (1/R_i) int_0^{V_i} g^-1(x) dx - I.V

        Note: the printed Eq. 7 has +I.V, but Eq. 8 (dE/dt = -sum dV/dt (...+I))
        and Eq. 3 both require -I.V, which is what is used here.
        """
        V = np.asarray(V, dtype=float)
        integral = self.act.int_ginv(V)
        return float(-0.5 * V @ self.T @ V
                     + np.sum(integral / self.R) / self.gain
                     - self.I @ V)

    def energy_from_u(self, u):
        """Eq. 7/14 evaluated from u; numerically stable near saturation."""
        u = np.asarray(u, dtype=float)
        V = self.output(u)
        integral = self.act.int_ginv_from_arg(self.gain * u)
        return float(-0.5 * V @ self.T @ V
                     + np.sum(integral / self.R) / self.gain
                     - self.I @ V)

    def run(self, u0, dt=0.05, max_steps=20000, tol=1e-8, record_energy=False):
        """Integrate until max |du/dt| < tol.

        Returns (u, V, converged, energies).
        """
        u = np.array(u0, dtype=float)
        energies = [self.energy_from_u(u)] if record_energy else []
        for _ in range(max_steps):
            if np.max(np.abs(self.du_dt(u))) < tol:
                return u, self.output(u), True, energies
            u = self.step(u, dt)
            if record_energy:
                energies.append(self.energy_from_u(u))
        return u, self.output(u), False, energies

    def run_from_output(self, V0, **kw):
        """Start from an output pattern V0 (clipped inside (-1, 1))."""
        V0 = np.clip(np.asarray(V0, dtype=float), -0.999, 0.999)
        return self.run(self.input_from_output(V0), **kw)
