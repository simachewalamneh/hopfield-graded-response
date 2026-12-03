"""Eqs. 8-10: E decreases monotonically along Eq. 5 trajectories."""
import numpy as np
import common  # noqa: F401
from hopfield_graded import ContinuousHopfield, ArcTanActivation, TanhActivation

rng = np.random.default_rng(0)
for act in (TanhActivation(), ArcTanActivation()):
    worst = 0.0
    for trial in range(20):
        A = rng.normal(size=(20, 20))
        T = (A + A.T) / (2 * np.sqrt(20))
        net = ContinuousHopfield(T, I=0.1 * rng.normal(size=20), gain=2.0, activation=act)
        _, _, conv, E = net.run(rng.normal(size=20), dt=0.005, max_steps=60000, record_energy=True)
        worst = max(worst, float(np.max(np.diff(E))))
    print(f"{act.name:7s} largest energy increase over 20 trials: {worst:.2e}  (should be <= ~0)")
