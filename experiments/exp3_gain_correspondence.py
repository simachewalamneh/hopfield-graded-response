"""Stable states of the continuous model vs the two-state model as gain varies.

Paper: high gain gives a 1:1 correspondence; lower gain can give fewer stable
states (minima disappear); very low gain leaves only V = 0.
"""
import numpy as np
import common  # noqa: F401
from hopfield_graded import (ContinuousHopfield, TwoStateHopfield, hebbian_weights,
                             random_patterns)

N, P, starts = 60, 4, 150
rng = np.random.default_rng(2)
T = hebbian_weights(random_patterns(P, N, rng))
disc = TwoStateHopfield(T)

found_disc = set()
for _ in range(starts):
    V, _, _ = disc.run(rng.choice([-1.0, 1.0], size=N), rng=rng)
    found_disc.add(tuple(V.astype(int)))
print(f"two-state stable states reached from {starts} random starts: {len(found_disc)}")

print("gain   distinct continuous minima   all map to two-state fixed points   mean |V| at minima")
for gain in (0.5, 1.0, 2.0, 5.0, 10.0, 50.0):
    net = ContinuousHopfield(T, gain=gain)
    minima, mapped_ok, mags = set(), True, []
    for _ in range(starts):
        _, V, conv, _ = net.run(rng.normal(size=N), dt=0.1, max_steps=6000, tol=1e-7)
        if np.max(np.abs(V)) < 1e-3:
            key = ("zero",)
        else:
            key = tuple(np.sign(V).astype(int))
            mapped_ok &= disc.is_stable(np.sign(V))
        minima.add(key)
        mags.append(float(np.mean(np.abs(V))))
    print(f"{gain:5.1f}  {len(minima):>10d}                  {str(mapped_ok):>8s}                       {np.mean(mags):.3f}")
