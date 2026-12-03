import numpy as np
from hopfield_graded import TwoStateHopfield, hebbian_weights, random_patterns, corrupt


def test_energy_never_increases():
    """Eqs. 3-4: every asynchronous update lowers (or keeps) E."""
    rng = np.random.default_rng(0)
    P = random_patterns(5, 60, rng)
    net = TwoStateHopfield(hebbian_weights(P))
    V0 = rng.choice([-1.0, 1.0], size=60)
    V, converged, E = net.run(V0, rng=1, record_energy=True)
    assert converged
    assert np.all(np.diff(E) <= 1e-12)
    assert net.is_stable(V)


def test_recall():
    rng = np.random.default_rng(4)
    P = random_patterns(4, 100, rng)
    net = TwoStateHopfield(hebbian_weights(P))
    V, converged, _ = net.run(corrupt(P[1], 0.1, rng), rng=5)
    assert converged and np.array_equal(V, P[1])
