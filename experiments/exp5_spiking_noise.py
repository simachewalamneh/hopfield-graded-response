"""Action-potential noise (Eqs. 15-16): fluctuations shrink as V0 -> 0 with F*V0 fixed."""
import numpy as np
import common  # noqa: F401
from hopfield_graded import (ContinuousHopfield, simulate_spiking, hebbian_weights,
                             random_patterns)

N, rng = 40, np.random.default_rng(3)
P = random_patterns(2, N, rng)
T = hebbian_weights(P)
FV0 = 2.0
det = ContinuousHopfield(FV0 * T, gain=3.0)
u0 = 0.3 * P[0] + 0.05 * rng.normal(size=N)
u_det, _, _, _ = det.run(u0, dt=0.01, max_steps=6000)
print("F*V0 = 2 fixed; deviation of time-averaged spiking u from the deterministic fixed point")
print("V0        F        rms fluctuation   rms deviation of mean   sign agreement")
for V0 in (0.02, 0.005, 0.001):
    F = FV0 / V0
    dt = min(1e-3, 0.2 / F)          # keep spike probability per step <= 0.2
    steps = int(8.0 / dt)            # total time 8 = 8 RC
    traj, _ = simulate_spiking(T, u0, F=F, V0=V0, gain=3.0, dt=dt, steps=steps, rng=rng)
    tail = traj[-steps // 4:]
    print(f"{V0:<8g}  {F:<8g} {tail.std(axis=0).mean():>12.4f}  {np.sqrt(np.mean((tail.mean(axis=0) - u_det) ** 2)):>16.4f}"
          f"   {np.mean(np.sign(tail.mean(axis=0)) == np.sign(u_det)):>12.2f}")
