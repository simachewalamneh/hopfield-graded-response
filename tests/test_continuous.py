import numpy as np
import pytest
from hopfield_graded import (ContinuousHopfield, ArcTanActivation, TanhActivation,
                             hebbian_weights, random_patterns)


def random_symmetric(n, rng):
    A = rng.normal(size=(n, n))
    return (A + A.T) / 2


@pytest.mark.parametrize("act", [TanhActivation(), ArcTanActivation()])
def test_energy_is_lyapunov(act):
    """Eqs. 8-10: dE/dt <= 0 along trajectories for symmetric T."""
    rng = np.random.default_rng(0)
    net = ContinuousHopfield(random_symmetric(12, rng), I=rng.normal(size=12) * 0.1,
                             gain=2.0, activation=act)
    u0 = rng.normal(size=12)
    _, _, converged, E = net.run(u0, dt=0.01, record_energy=True, max_steps=30000)
    E = np.array(E)
    assert converged
    assert np.all(np.diff(E) <= 1e-9)


def test_energy_derivative_matches_dynamics():
    """Eq. 9: dE/dt = -sum C g^-1'(V) (dV/dt)^2, checked by finite difference."""
    rng = np.random.default_rng(1)
    net = ContinuousHopfield(random_symmetric(6, rng), gain=1.5)
    u = rng.normal(size=6) * 0.5
    dt = 1e-6
    E0 = net.energy(net.output(u))
    E1 = net.energy(net.output(u + dt * net.du_dt(u)))
    dV = (net.output(u + dt * net.du_dt(u)) - net.output(u)) / dt
    # g^-1'(V) for the scaled map = (1/lambda) d g^-1 / dV = du/dV
    du_dV = (net.input_from_output(net.output(u) + 1e-6) -
             net.input_from_output(net.output(u) - 1e-6)) / 2e-6
    predicted = -np.sum(net.C * du_dV * dV ** 2)
    assert (E1 - E0) / dt == pytest.approx(predicted, rel=1e-3, abs=1e-6)


def test_recall_stored_pattern():
    rng = np.random.default_rng(2)
    P = random_patterns(3, 100, rng)
    net = ContinuousHopfield(hebbian_weights(P), gain=10.0)
    start = P[0].copy()
    start[:15] *= -1
    _, V, converged, _ = net.run_from_output(start * 0.9, dt=0.1)
    assert converged
    assert np.array_equal(np.sign(V), P[0])


def test_low_gain_collapses_to_zero():
    """Very small lambda: the only minimum is V = 0."""
    rng = np.random.default_rng(3)
    P = random_patterns(3, 50, rng)
    net = ContinuousHopfield(hebbian_weights(P), gain=0.2)
    _, V, converged, _ = net.run(rng.normal(size=50), dt=0.1)
    assert converged
    assert np.max(np.abs(V)) < 1e-6


def test_external_input_sign_in_energy():
    """Eq. 8 needs -I.V in the energy (printed Eq. 7 has +I.V); strong I exposes a wrong sign."""
    rng = np.random.default_rng(5)
    net = ContinuousHopfield(random_symmetric(10, rng) / np.sqrt(10),
                             I=rng.normal(size=10), gain=2.0)
    _, _, converged, E = net.run(rng.normal(size=10), dt=0.005, record_energy=True, max_steps=60000)
    assert converged
    assert np.all(np.diff(np.array(E)) <= 1e-9)
