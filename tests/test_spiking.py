import numpy as np
from hopfield_graded import ContinuousHopfield, simulate_spiking, hebbian_weights, random_patterns


def test_spiking_matches_deterministic_in_small_quantum_limit():
    rng = np.random.default_rng(0)
    P = random_patterns(2, 30, rng)
    T = hebbian_weights(P)
    F, V0 = 2000.0, 0.001           # F * V0 = 2
    det = ContinuousHopfield(F * V0 * T, gain=3.0)
    u0 = 0.3 * P[0] + 0.05 * rng.normal(size=30)
    u_det, _, _, _ = det.run(u0, dt=0.01, max_steps=5000)
    traj, _ = simulate_spiking(T, u0, F=F, V0=V0, gain=3.0, dt=1e-4, steps=60000, rng=1)
    u_spk = traj[-15000:].mean(axis=0)
    assert np.array_equal(np.sign(u_spk), np.sign(u_det))
    assert np.corrcoef(u_spk, u_det)[0, 1] > 0.95
