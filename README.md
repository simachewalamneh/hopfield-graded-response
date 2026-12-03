# hopfield-graded-response

NumPy implementation of J. J. Hopfield (1984), *Neurons with graded response have collective computational properties like those of two-state neurons*, PNAS 81, 3088-3092. No deep-learning frameworks.

Companion to [hopfield-network-from-scratch](https://github.com/simachewalamneh/hopfield-network-from-scratch) (the 1982 two-state model).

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

**Paper erratum handled:** printed Eq. 7 has `+ sum I_i V_i`, but Eq. 8 and Eq. 3 require `- sum I_i V_i`. The code uses the minus sign; `tests/test_continuous.py` guards it.

## Install and run

```bash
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

## What the experiments show

1. **exp1:** E never increases along Eq. 5 trajectories (symmetric T), to machine precision.
2. **exp2:** both models recall corrupted patterns; both degrade near capacity (about 0.14 N patterns).
3. **exp3:** every continuous minimum maps to a two-state fixed point; at low gain minima disappear; very low gain leaves only V = 0.
4. **exp4:** with T12 = T21 = 1 and lambda = 1.4, the two minima sit inside the unit square and approach the corners as gain grows.
5. **exp5:** with F*V0 fixed and V0 -> 0, spiking noise shrinks toward the deterministic Eq. 5 solution.

## Notes

- Patterns are +/-1; the Hebbian rule is `T = (1/N) sum xi xi^T` with zero diagonal.
- The spiking model uses signed outputs in [-1, 1] so the +/-1 pattern analysis carries over.
- Tests: `tests/` (14 tests).

## License

MIT
