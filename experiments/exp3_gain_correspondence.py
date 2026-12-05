"""Stable states of the continuous model vs the two-state model as gain varies.

Paper: high gain gives a 1:1 correspondence; lower gain can give fewer stable
states; very low gain leaves only V = 0.

Checks per gain:
  (a) every minimum reached from random starts maps to a two-state fixed point;
  (b) direct 1:1 test: start the continuous model at 0.9 * s for every
      two-state fixed point s and count how many stay at sign pattern s.
Two-state fixed points are split into strict (every neuron has a nonzero local
field) and marginal (some neuron has exactly zero field, so Eq. 2 leaves it
unchanged). Marginal states have no restoring force, so they are not expected
to persist as continuous minima at any gain.
"""
import numpy as np
import common  # noqa: F401
from hopfield_graded import (ContinuousHopfield, TwoStateHopfield, hebbian_weights,
                             random_patterns)

N, P, starts = 60, 4, 150
rng = np.random.default_rng(2)
T = hebbian_weights(random_patterns(P, N, rng))
disc = TwoStateHopfield(T)

fixed = {}
for _ in range(2000):
    V, _, _ = disc.run(rng.choice([-1.0, 1.0], size=N), rng=rng)
    fixed[tuple(V.astype(int))] = V
fixed = list(fixed.values())
strict = [bool(np.min(np.abs(disc.local_field(s))) > 1e-9) for s in fixed]
n_strict = sum(strict)
print(f"two-state fixed points found from 2000 random starts: {len(fixed)} "
      f"({n_strict} strict, {len(fixed) - n_strict} marginal)")
print(f"continuous random starts per gain: {starts}")
print("gain    minima_from_random   all_map_to_two-state   strict_retained   marginal_retained   mean|V|")
for gain in (0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0):
    net = ContinuousHopfield(T, gain=gain)
    minima, mapped_ok, mags = set(), True, []
    for _ in range(starts):
        _, V, conv, _ = net.run(rng.normal(size=N), dt=0.02, max_steps=40000, tol=1e-8)
        if np.max(np.abs(V)) < 1e-3:
            minima.add(("zero",))
        else:
            minima.add(tuple(np.sign(V).astype(int)))
            mapped_ok &= disc.is_stable(np.sign(V))
        mags.append(float(np.mean(np.abs(V))))
    ks = km = 0
    for s, st in zip(fixed, strict):
        _, V, conv, _ = net.run_from_output(0.9 * s, dt=0.02, max_steps=40000, tol=1e-8)
        ok = np.array_equal(np.sign(V), s) and np.max(np.abs(V)) > 1e-3
        ks += int(ok and st)
        km += int(ok and not st)
    print(f"{gain:6.1f}  {len(minima):>10d}           {str(mapped_ok):>8s}"
          f"              {ks:>3d}/{n_strict}            {km:>3d}/{len(fixed) - n_strict}"
          f"              {np.mean(mags):.3f}")
