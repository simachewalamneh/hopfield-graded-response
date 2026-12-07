"""Original two-state stochastic (asynchronous) model, Eqs. 1-4."""
import numpy as np


class TwoStateHopfield:
    """V_i in {-1, +1}. Each update samples one neuron (Eq. 2)."""

    def __init__(self, T, I=None, U=None):
        self.T = np.asarray(T, dtype=float)
        n = self.T.shape[0]
        self.n = n
        self.I = np.zeros(n) if I is None else np.asarray(I, dtype=float)
        self.U = np.zeros(n) if U is None else np.asarray(U, dtype=float)
        # Eq. 1 sums over j != i, so the diagonal is removed once here.
        self._T0 = self.T.copy()
        np.fill_diagonal(self._T0, 0.0)

    def energy(self, V):
        """Eq. 3: E = -1/2 sum_{i!=j} T_ij V_i V_j - sum I_i V_i + sum U_i V_i."""
        V = np.asarray(V, dtype=float)
        return float(-0.5 * V @ self._T0 @ V - self.I @ V + self.U @ V)

    def local_field(self, V):
        """H_i - U_i with H_i from Eq. 1 (j != i)."""
        return self._T0 @ V + self.I - self.U

    def update_neuron(self, V, i):
        """Eq. 2 for one neuron; unchanged when the field is exactly zero."""
        field = self._T0[i] @ V + self.I[i] - self.U[i]
        if field > 0:
            V[i] = 1.0
        elif field < 0:
            V[i] = -1.0
        return V

    def is_stable(self, V):
        """A state is a fixed point if no neuron wants to change."""
        field = self.local_field(np.asarray(V, dtype=float))
        return bool(np.all((np.sign(field) == np.asarray(V)) | (field == 0)))

    def run(self, V0, max_sweeps=100, rng=None, record_energy=False):
        """Asynchronous random-order sweeps until no neuron changes.

        Returns (V, converged, energies).
        """
        rng = np.random.default_rng(rng)
        V = np.array(V0, dtype=float)
        energies = [self.energy(V)] if record_energy else []
        for _ in range(max_sweeps):
            changed = False
            for i in rng.permutation(self.n):
                old = V[i]
                self.update_neuron(V, i)
                if V[i] != old:
                    changed = True
                    if record_energy:
                        energies.append(self.energy(V))
            if not changed:
                return V, True, energies
        return V, False, energies
