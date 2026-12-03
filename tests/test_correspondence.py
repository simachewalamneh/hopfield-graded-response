import numpy as np
from hopfield_graded import (ContinuousHopfield, TwoStateHopfield,
                             hebbian_weights, random_patterns)


def test_high_gain_fixed_points_are_two_state_fixed_points():
    """Paper: for large lambda the stable points of the continuous system
    correspond to the stable points of the stochastic system."""
    rng = np.random.default_rng(7)
    P = random_patterns(3, 40, rng)
    T = hebbian_weights(P)
    cont = ContinuousHopfield(T, gain=50.0)
    disc = TwoStateHopfield(T)
    for _ in range(10):
        _, V, converged, _ = cont.run(rng.normal(size=40), dt=0.05, max_steps=40000)
        assert converged
        assert disc.is_stable(np.sign(V))


def test_continuous_minimum_is_inside_cube_at_finite_gain():
    rng = np.random.default_rng(8)
    P = random_patterns(2, 30, rng)
    net = ContinuousHopfield(hebbian_weights(P), gain=5.0)
    _, V, converged, _ = net.run_from_output(P[0] * 0.5, dt=0.05)
    assert converged
    assert np.all(np.abs(V) < 1.0)
    assert np.array_equal(np.sign(V), P[0])
