# hopfield-graded-response

NumPy implementation of J. J. Hopfield (1984), *Neurons with graded response have collective computational properties like those of two-state neurons*, PNAS 81, 3088-3092. No deep-learning frameworks.

Companion to [hopfield-network-from-scratch](https://github.com/simachewalamneh/hopfield-network-from-scratch), which implements the 1982 two-state model.

## Paper-to-code map

| Paper | Code |
|---|---|
| Eqs. 1-2 two-state asynchronous rule | `TwoStateHopfield.update_neuron`, `.run` |
| Eqs. 3-4 discrete energy | `TwoStateHopfield.energy` |
| Eq. 5 RC dynamics `C du/dt = T V - u/R + I` | `ContinuousHopfield.du_dt`, `.step` (RK4) |
| Fig. 1 sigmoid, inverse, integral of inverse | `activations.py` |
| Eqs. 7, 11, 14 continuous energy (Liapunov function) | `ContinuousHopfield.energy`, `.energy_from_u` |
| Eq. 13 gain scaling (lambda) | `gain` argument |
| Fig. 3 two-neuron system | `experiments/exp4_two_neuron.py` |
| Eqs. 15-16 action potentials | `spiking.simulate_spiking` |

**Paper erratum handled:** printed Eq. 7 has `+ sum I_i V_i`, but Eqs. 3 and 8 require `- sum I_i V_i`. The code uses the minus sign, and `tests/test_continuous.py` guards it.

## Run everything

```bash
set -e
pip install -e ".[dev]"
pytest
python experiments/exp1_energy_descent.py
python experiments/exp2_recall.py
python experiments/exp3_gain_correspondence.py
python experiments/exp4_two_neuron.py
python experiments/exp5_spiking_noise.py
```

## Quick use

```python
import numpy as np
from hopfield_graded import ContinuousHopfield, hebbian_weights, random_patterns, corrupt

P = random_patterns(5, 100, rng=0)
net = ContinuousHopfield(hebbian_weights(P), gain=10.0)
u, V, converged, _ = net.run_from_output(0.9 * corrupt(P[0], 0.15, rng=1))
print(converged, np.array_equal(np.sign(V), P[0]))
```

## Results and interpretation

### Tests

```
collected 15 items

tests/test_activations.py ....              [ 26%]
tests/test_continuous.py ......             [ 66%]
tests/test_correspondence.py ..             [ 80%]
tests/test_discrete.py ..                   [ 93%]
tests/test_spiking.py .                     [100%]

15 passed in 4.20s
```

All 15 pass. They check: the sigmoid, its inverse and the integral of the inverse; energy descent (Eqs. 8-10) including the `-I.V` sign; recall of a stored pattern; collapse to V = 0 at low gain; high-gain correspondence between the two models; the two-state energy rule (Eqs. 3-4); and agreement of the spiking model with Eq. 5 for small quanta.

### exp1: energy descent (Eqs. 8-10)

```
tanh    largest energy increase over 20 trials: 6.22e-15  (should be <= ~0)
arctan  largest energy increase over 20 trials: 4.44e-15  (should be <= ~0)
```

Over 20 random symmetric networks per activation, the largest energy increase is about 1e-15, which is floating-point rounding. The energy E is a Liapunov function: it never increases along Eq. 5 trajectories, so the system settles into minima and cannot oscillate. This holds for both sigmoids.

### exp2: recall of corrupted patterns

```
N=200, gain=10, 20 trials per cell; entries are mean final overlap (continuous / two-state)
P  flip=0.05  flip=0.15  flip=0.25
4  1.00/1.00  1.00/1.00  1.00/1.00
10 1.00/1.00  1.00/1.00  1.00/1.00
20 1.00/1.00  1.00/1.00  0.96/0.94
30 0.91/0.99  0.98/0.92  0.53/0.58
```

Overlap 1.00 means exact recall. Up to P = 20 (0.10 N) both models recall perfectly from 5% and 15% corruption, and nearly perfectly from 25%. At P = 30 (0.15 N) the load is above the usual Hebbian capacity of about 0.14 N, so recall degrades for both. There the two models differ in both directions (continuous lower at 5%, higher at 15%) with only 20 trials per cell, so no model is better: the continuous model behaves like the two-state model, as the paper claims.

### exp3: stable states versus gain (Eq. 13)

```
two-state stable states reached from 150 random starts: 22
gain   distinct continuous minima   all map to two-state fixed points   mean |V| at minima
  0.5           1                      True                       0.000
  1.0           2                      True                       0.510
  2.0           8                      True                       0.907
  5.0           9                      True                       0.998
 10.0          15                      True                       0.999
 50.0          16                      True                       1.000
```

- **Low gain:** at 0.5 only the V = 0 state exists (all minima have disappeared). At 1.0 only 2 survive.
- **Growing gain:** the number of minima rises and approaches the two-state count. Counts come from 150 random starts, so they are lower bounds, and 16 of the 22 two-state states were reached at gain 50.
- **Correspondence:** every continuous minimum, after taking signs, is a fixed point of the two-state model (`True` in every row). Lower gain gives fewer stable states, but none that the two-state model lacks.
- **Saturation:** mean |V| goes from 0.51 to 1.000, so minima move from the interior to the cube corners as gain increases.

### exp4: two-neuron system (paper Fig. 3)

```
stable points (V1, V2) and energies:
  (-0.5729, -0.5729)   E = -0.0530
  (+0.5729, +0.5729)   E = -0.0530

  gain=  1.4  V=(+0.5729, +0.5729)  distance to (1,1) = 0.6040
  gain=  3.0  V=(+0.8430, +0.8430)  distance to (1,1) = 0.2220
  gain= 10.0  V=(+0.9577, +0.9577)  distance to (1,1) = 0.0598
  gain= 50.0  V=(+0.9918, +0.9918)  distance to (1,1) = 0.0116
```

With T12 = T21 = 1 and lambda = 1.4 there are two symmetric minima of equal energy, near the lower-left and upper-right corners, as in Fig. 3. They sit inside the unit square, not at the corners. As gain grows the distance to the corner falls from 0.604 to 0.012, so the corners are reached only in the infinite-gain limit.

### exp5: action-potential noise (Eqs. 15-16)

```
F*V0 = 2 fixed; deviation of time-averaged spiking u from the deterministic fixed point
V0        F        rms fluctuation   rms deviation of mean   sign agreement
0.02      100            0.0162            0.0192           1.00
0.005     400            0.0072            0.0047           1.00
0.001     2000           0.0051            0.0048           1.00
```

With F*V0 fixed, shrinking the spike quantum V0 reduces the noise: from V0 = 0.02 to 0.005 the fluctuation falls from 0.0162 to 0.0072 and the deviation from the deterministic solution from 0.0192 to 0.0047. At V0 = 0.001 the values barely change from V0 = 0.005, so there the remaining error is limited by the finite simulation window, not by spike noise. The sign agreement is 1.00 in every row: the stored memory is retrieved even with the largest quantal noise, so a small amount of spike noise does not disturb the minimum-seeking behavior, as the paper argues.

## Notes

- Patterns are +/-1. The Hebbian rule is `T = (1/N) sum xi xi^T` with zero diagonal.
- The spiking model uses signed outputs in [-1, 1] so the +/-1 pattern analysis carries over.
- Tests live in `tests/`.

## License

MIT