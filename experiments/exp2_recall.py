"""Content-addressable memory: continuous vs two-state recall of corrupted patterns.

100 trials per cell, mean overlap +/- standard error, perfect-recall rate
(overlap >= 0.99), and the number of continuous runs that did not converge.
"""
import numpy as np
import common  # noqa: F401
from hopfield_graded import (ContinuousHopfield, TwoStateHopfield, hebbian_weights,
                             random_patterns, corrupt, overlap)

N, trials, gain = 200, 100, 10.0
rng = np.random.default_rng(1)
print(f"N={N}, gain={gain}, {trials} trials per row. overlap = mean +/- s.e.m.; perfect = fraction with overlap >= 0.99")
print("P   flip   cont_overlap      two-state_overlap   cont_perfect  two-state_perfect  cont_not_converged")
for P in (4, 10, 20, 30):
    for flip in (0.05, 0.15, 0.25):
        oc, od, nonconv = [], [], 0
        for _ in range(trials):
            pats = random_patterns(P, N, rng)
            T = hebbian_weights(pats)
            start = corrupt(pats[0], flip, rng)
            cont = ContinuousHopfield(T, gain=gain)
            _, V, conv, _ = cont.run_from_output(start * 0.9, dt=0.1, max_steps=3000, tol=1e-6)
            nonconv += int(not conv)
            Vd, _, _ = TwoStateHopfield(T).run(start, rng=rng)
            oc.append(overlap(V, pats[0]))
            od.append(overlap(Vd, pats[0]))
        oc, od = np.array(oc), np.array(od)
        sem = lambda x: x.std(ddof=1) / np.sqrt(len(x))
        print(f"{P:<3d} {flip:<5.2f}  {oc.mean():.3f} +/- {sem(oc):.3f}   {od.mean():.3f} +/- {sem(od):.3f}"
              f"      {np.mean(oc >= 0.99):.2f}          {np.mean(od >= 0.99):.2f}              {nonconv}")
