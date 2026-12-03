"""Content-addressable memory: continuous vs two-state recall of corrupted patterns."""
import numpy as np
import common  # noqa: F401
from hopfield_graded import (ContinuousHopfield, TwoStateHopfield, hebbian_weights,
                             random_patterns, corrupt, overlap)

N, trials = 200, 20
rng = np.random.default_rng(1)
print(f"N={N}, gain=10, {trials} trials per cell; entries are mean final overlap (continuous / two-state)")
print("P  " + "  ".join(f"flip={f:.2f}" for f in (0.05, 0.15, 0.25)))
for P in (4, 10, 20, 30):
    row = []
    for flip in (0.05, 0.15, 0.25):
        oc, od = [], []
        for _ in range(trials):
            pats = random_patterns(P, N, rng)
            T = hebbian_weights(pats)
            start = corrupt(pats[0], flip, rng)
            cont = ContinuousHopfield(T, gain=10.0)
            _, V, _, _ = cont.run_from_output(start * 0.9, dt=0.1, max_steps=3000, tol=1e-6)
            disc = TwoStateHopfield(T)
            Vd, _, _ = disc.run(start, rng=rng)
            oc.append(overlap(V, pats[0]))
            od.append(overlap(Vd, pats[0]))
        row.append(f"{np.mean(oc):.2f}/{np.mean(od):.2f}")
    print(f"{P:<3d}" + "  ".join(f"{r:>9s}" for r in row))
