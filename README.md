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

**Paper erratum handled:** printed Eq. 7 has `+ sum I_i V_i`, but Eqs. 3 and 8 require `- sum I_i V_i`. With the printed sign the energy rose by about 1e-4 to 1e-3 (proportional to dt). The code uses the minus sign, and `tests/test_continuous.py` guards it.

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

All random generators are seeded, so the outputs below reproduce exactly. Exp3 and exp5 each take about a minute or more.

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

15 passed
```

All 15 pass. They check the sigmoid, its inverse and the integral of the inverse; energy descent (Eqs. 8-10) including the `-I.V` sign; recall of a stored pattern; collapse to V = 0 at low gain; high-gain correspondence between the two models; the two-state energy rule (Eqs. 3-4); and agreement of the spiking model with Eq. 5 for small quanta.

### exp1: energy descent (Eqs. 8-10)

```
tanh    largest energy increase over 20 trials: 6.22e-15  (should be <= ~0)
arctan  largest energy increase over 20 trials: 4.44e-15  (should be <= ~0)
```

RK4 integration of Eq. 5 for 20 random symmetric networks per activation (gain 2, small random external input). At every step the energy (Eq. 7 with the 1/lambda scaling of Eq. 14) is evaluated and the largest increase recorded. Theory requires dE/dt <= 0. The largest increase is about 6e-15, which is floating-point roundoff near convergence. The energy is therefore a Liapunov function for the implemented dynamics: trajectories descend to minima and cannot oscillate. This holds for both sigmoids. It shows the energy and the dynamics are consistent with each other, not that every part of the code is validated.

### exp2: recall of corrupted patterns

```
N=200, gain=10.0, 100 trials per row. overlap = mean +/- s.e.m.; perfect = fraction with overlap >= 0.99
P   flip   cont_overlap      two-state_overlap   cont_perfect  two-state_perfect  cont_not_converged
4   0.05   1.000 +/- 0.000   1.000 +/- 0.000      1.00          1.00              0
4   0.15   1.000 +/- 0.000   1.000 +/- 0.000      1.00          1.00              0
4   0.25   1.000 +/- 0.000   1.000 +/- 0.000      1.00          1.00              0
10  0.05   1.000 +/- 0.000   1.000 +/- 0.000      1.00          1.00              0
10  0.15   1.000 +/- 0.000   1.000 +/- 0.000      1.00          1.00              0
10  0.25   0.996 +/- 0.004   1.000 +/- 0.000      0.99          1.00              0
20  0.05   0.985 +/- 0.008   0.996 +/- 0.003      0.96          0.97              0
20  0.15   0.983 +/- 0.007   0.991 +/- 0.004      0.89          0.90              0
20  0.25   0.969 +/- 0.010   0.959 +/- 0.012      0.83          0.80              0
30  0.05   0.866 +/- 0.022   0.930 +/- 0.014      0.53          0.55              0
30  0.15   0.861 +/- 0.023   0.849 +/- 0.023      0.52          0.51              0
30  0.25   0.723 +/- 0.031   0.704 +/- 0.028      0.40          0.25              0
```

Overlap 1 means exact recall. Both models recall perfectly up to P = 10 (0.05 N) and almost perfectly at P = 20 (0.10 N). At P = 30 (0.15 N) recall degrades for both, because the load is at or above the usual Hebbian capacity of about 0.14 N (a figure from the literature, not from the 1984 paper). The two models agree within about one standard error in almost every row. The one clear gap is P = 30 at 5% flips, where the two-state model is about 2.5 standard errors higher; the perfect-recall rates there are equal (0.53 vs 0.55), so the gap comes from partial failures, not from more failed retrievals. No continuous run failed to converge. Conclusion: the continuous model recalls like the two-state model, as the paper claims.

### exp3: stable states versus gain (Eq. 13)

```
two-state fixed points found from 2000 random starts: 38 (26 strict, 12 marginal)
continuous random starts per gain: 150
gain    minima_from_random   all_map_to_two-state   strict_retained   marginal_retained   mean|V|
   0.5           1               True                0/26              0/12   0.000
   1.0           2               True                0/26              2/12   0.510
   2.0           8               True                8/26              0/12   0.907
   5.0           9               True               10/26              0/12   0.998
  10.0          15               True               18/26              0/12   0.999
  50.0          19               True               24/26              0/12   1.000
 200.0          14               True               26/26              0/12   1.000
1000.0          15               True               26/26              0/12   1.000
```

A two-state fixed point is *strict* if every neuron has a nonzero local field, and *marginal* if some neuron has exactly zero field (Eq. 2 then leaves it unchanged).

- **Correspondence:** every continuous minimum reached from random starts, after taking signs, is a two-state fixed point (`True` in every row). No state appears that the two-state model lacks.
- **Low gain:** at 0.5 only V = 0 exists. At 1.0 only 2 minima remain, with mean |V| of 0.51, inside the cube. These 2 are marginal states.
- **1:1 correspondence:** the number of strict two-state states that remain continuous minima rises with gain: 8/26 at gain 2, 18/26 at 10, 24/26 at 50, and 26/26 at 200 and 1000. The paper's 1:1 correspondence therefore holds for strictly stable states, and it requires a gain large compared with the inverse of the smallest local field.
- **Marginal states:** these are not retained at gain 5 or above, since they have no restoring force.
- **Caveat:** the minima counts from random starts depend on which basins are sampled, so they are lower bounds. The drop from 19 (gain 50) to 14-15 (gain 200, 1000) reflects sampling, not lost minima, as the retained test shows.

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

With T12 = T21 = 1 and lambda = 1.4 there are two mirror-image minima of equal energy, near the lower-left and upper-right corners, as in the Fig. 3 caption (the paper's Discussion text says upper-left and lower-right, which is inconsistent with T12 = +1). They sit inside the unit square, not at the corners. The gain sweep follows the minimum reached from the start (0.5, 0.5): its distance to the corner (1, 1) falls from 0.604 to 0.012 as gain goes from 1.4 to 50, so the corners are reached only in the infinite-gain limit.

### exp5: action-potential noise (Eqs. 15-16)

```
deterministic reference converged: True
F*V0=2.0, 5 seeds, run time 20.0, window t >= 5.0 (mean +/- std over seeds)
V0       F       fluct              fluct/sqrt(V0)    dev_of_window_mean   sign_agreement
0.02    100     0.0272 +/- 0.0029   0.1922            0.0092 +/- 0.0041    1.00
0.005   400     0.0125 +/- 0.0008   0.1770            0.0059 +/- 0.0026    1.00
0.002   1000    0.0091 +/- 0.0009   0.2027            0.0033 +/- 0.0019    1.00
0.001   2000    0.0058 +/- 0.0002   0.1824            0.0029 +/- 0.0005    1.00
```

With F*V0 fixed, the quantal noise coefficient of Eq. 16 scales with V0, so the rms fluctuation of u should scale as sqrt(V0). The column fluct/sqrt(V0) stays between 0.18 and 0.20, consistent with that scaling. The deviation of the window-averaged u from the deterministic fixed point falls from 0.0092 to 0.0029 as V0 shrinks, so the spiking system approaches Eq. 5 in the limit the paper describes (the middle rows overlap within one standard deviation across seeds). This deviation includes sampling noise of the window mean, so it is an upper bound on the true bias. Sign agreement is 1.00 in every row: the stored memory is retrieved at all noise levels. These values differ from an earlier shorter-window run; the longer, stationary window used here is the more reliable one.

## Overall

The experiments support the paper's central claim: graded-response neurons keep the collective memory behavior of two-state neurons. The energy is a Liapunov function (exp1), recall matches the two-state model (exp2), stable states correspond one-to-one at high gain and disappear at low gain (exp3, exp4), and spike noise vanishes in the stated limit (exp5). The tests check consistency with the paper's equations, not its biological claims.

## Notes

- Patterns are +/-1. The Hebbian rule is `T = (1/N) sum xi xi^T` with zero diagonal.
- The spiking model uses signed outputs in [-1, 1] so the +/-1 pattern analysis carries over.
- Tests live in `tests/`.

## License

MIT