"""Action-potential (spiking) version, Eqs. 15-16.

Neuron j emits a signed spike (sign of g) with probability F|g(lambda u_j)| dt per step
(a signed output in [-1, 1] is used so the +/-1 pattern analysis carries over). A spike
delivers a quantal charge V0 T_ij to neuron i, i.e. u_i jumps by V0 T_ij / C.
Between spikes u_i decays with rate 1/(R C). In the limit V0 -> 0, F -> inf
with F V0 fixed this reduces to Eq. 5 with T replaced by F V0 T.
"""
import numpy as np

from .activations import TanhActivation


def simulate_spiking(T, u0, C=1.0, R=1.0, F=1000.0, V0=0.001, gain=1.0,
                     activation=None, dt=1e-3, steps=5000, rng=None):
    """Return (u_trajectory, spike_counts). Trajectory shape (steps+1, N)."""
    rng = np.random.default_rng(rng)
    act = activation if activation is not None else TanhActivation()
    T = np.asarray(T, dtype=float)
    u = np.array(u0, dtype=float)
    traj = np.empty((steps + 1, u.size))
    traj[0] = u
    counts = np.zeros(u.size, dtype=int)
    for t in range(steps):
        p = np.clip(F * act.g(gain * u) * dt, -1.0, 1.0)
        # outputs are in [-1, 1]; use |p| as spike probability and keep the sign
        fired = (rng.random(u.size) < np.abs(p)) * np.sign(p)
        counts += np.abs(fired).astype(int)
        u = u + dt * (-u / (R * C)) + (V0 / C) * (T @ fired)
        traj[t + 1] = u
    return traj, counts
