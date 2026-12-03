"""Two-neuron, two-stable-state system of the paper's Fig. 3.

T12 = T21 = 1, lambda = 1.4, g(u) = (2/pi) arctan(pi u / 2). Prints the stable
points and the energy on a coarse grid (text only).
"""
import numpy as np
import common  # noqa: F401
from hopfield_graded import ContinuousHopfield, ArcTanActivation

T = np.array([[0.0, 1.0], [1.0, 0.0]])
net = ContinuousHopfield(T, gain=1.4, activation=ArcTanActivation())

rng = np.random.default_rng(0)
minima = []
for _ in range(60):
    _, V, conv, _ = net.run(rng.uniform(-3, 3, size=2), dt=0.05, tol=1e-10)
    if conv and not any(np.allclose(V, m, atol=1e-4) for m in minima):
        minima.append(V)
print("stable points (V1, V2) and energies:")
for m in minima:
    print(f"  ({m[0]:+.4f}, {m[1]:+.4f})   E = {net.energy(m):+.4f}")
print("The minima lie inside the unit square, displaced from the corners (+-1, +-1)")
print("toward the interior; the corners themselves are only reached as gain -> infinity.")

print("\nmin-energy point distance from the corner as gain grows:")
for gain in (1.4, 3.0, 10.0, 50.0):
    n2 = ContinuousHopfield(T, gain=gain, activation=ArcTanActivation())
    _, V, _, _ = n2.run([0.5, 0.5], dt=0.05, tol=1e-10)
    print(f"  gain={gain:5.1f}  V=({V[0]:+.4f}, {V[1]:+.4f})  distance to (1,1) = {np.linalg.norm(V - 1):.4f}")
