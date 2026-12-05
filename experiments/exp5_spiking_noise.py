"""Action-potential noise (Eqs. 15-16) with F*V0 fixed.

5 seeds per row, long stationary window. Theory: the noise coefficient scales
with V0, so rms fluctuation should scale as sqrt(V0); the column
fluct/sqrt(V0) should then be roughly constant.
"""
import numpy as np
import common  # noqa: F401
from hopfield_graded import (ContinuousHopfield, simulate_spiking, hebbian_weights,
                             random_patterns)

N, seeds, FV0, gain = 40, 5, 2.0, 3.0
t_total, t_burn = 20.0, 5.0
rng = np.random.default_rng(3)
P = random_patterns(2, N, rng)
T = hebbian_weights(P)
u0 = 0.3 * P[0] + 0.05 * rng.normal(size=N)
u_det, _, conv, _ = ContinuousHopfield(FV0 * T, gain=gain).run(u0, dt=0.01, max_steps=20000)
print(f"deterministic reference converged: {conv}")
print(f"F*V0={FV0}, {seeds} seeds, run time {t_total}, window t >= {t_burn} (mean +/- std over seeds)")
print("V0       F       fluct              fluct/sqrt(V0)    dev_of_window_mean   sign_agreement")
for V0 in (0.02, 0.005, 0.002, 0.001):
    F = FV0 / V0
    dt = min(1e-3, 0.2 / F)
    steps = int(t_total / dt)
    burn = int(t_burn / dt)
    fl, dev, sg = [], [], []
    for s in range(seeds):
        traj, _ = simulate_spiking(T, u0, F=F, V0=V0, gain=gain, dt=dt, steps=steps, rng=100 + s)
        w = traj[burn:]
        fl.append(w.std(axis=0).mean())
        dev.append(np.sqrt(np.mean((w.mean(axis=0) - u_det) ** 2)))
        sg.append(np.mean(np.sign(w.mean(axis=0)) == np.sign(u_det)))
    fl, dev = np.array(fl), np.array(dev)
    print(f"{V0:<7g} {F:<7g} {fl.mean():.4f} +/- {fl.std():.4f}   {np.mean(fl) / np.sqrt(V0):.4f}"
          f"            {dev.mean():.4f} +/- {dev.std():.4f}    {np.mean(sg):.2f}")
