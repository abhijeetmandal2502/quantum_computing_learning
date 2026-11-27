"""Chapter 00 — Math toolkit for quantum computing.

Runs every formula from notes 00.1–00.5 in NumPy and asserts the results,
ending with the 1-qubit state-vector simulator from the chapter's hands-on task.

    python 00_math_toolkit.py
"""
from functools import reduce

import numpy as np

rng = np.random.default_rng(42)
np.set_printoptions(precision=4, suppress=True)

# Shared building blocks
ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
plus, minus = H @ ket0, H @ ket1


def dag(m):
    return m.conj().T


def section(title):
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------- 00.1
section("00.1 Complex numbers")
z = 3 + 4j
r, theta = abs(z), np.angle(z)
print(f"z = {z}, r = {r}, θ = {np.degrees(theta):.2f}°, z* = {np.conj(z)}")
assert np.isclose(r, 5)
assert np.isclose(z * np.conj(z), 25)
assert np.isclose(r * np.exp(1j * theta), z)                        # polar ↔ rectangular
t = 0.7
assert np.isclose(np.exp(1j * t), np.cos(t) + 1j * np.sin(t))     # Euler
rotated = z * np.exp(1j * np.pi / 2)
print(f"z · e^(iπ/2) = {rotated}  (rotated 90°, length {abs(rotated)})")
assert np.isclose(abs(rotated), 5)
amp = 0.6 + 0.8j
assert np.isclose(abs(amp) ** 2, abs(np.exp(1j * 1.234) * amp) ** 2)  # global phase invisible
print("constructive:", abs(0.5 + 0.5) ** 2, " destructive:", round(abs(0.5 + 0.5 * np.exp(1j * np.pi)) ** 2, 10))

# ---------------------------------------------------------------- 00.2
section("00.2 Vectors & inner products")
v = np.array([1, 1j])
print("np.dot(v, v)  =", np.dot(v, v), "  ← no conjugate (wrong)")
print("np.vdot(v, v) =", np.vdot(v, v), "  ← conjugated (right)")
psi = v / np.linalg.norm(v)
assert np.isclose(np.linalg.norm(psi), 1)
assert np.isclose(np.vdot(plus, minus), 0)                          # orthogonal
assert np.isclose(abs(np.vdot(ket0, plus)) ** 2, 0.5)               # P(0) for |+>
assert np.allclose(ket0, (plus + minus) / np.sqrt(2))               # change of basis
print("|0><0| =\n", np.outer(ket0, ket0.conj()).real)

# ---------------------------------------------------------------- 00.3
section("00.3 Matrices: unitary, Hermitian, eigen")
for name, m in {"X": X, "Y": Y, "Z": Z, "H": H}.items():
    unitary = np.allclose(dag(m) @ m, I)
    hermitian = np.allclose(dag(m), m)
    print(f"{name}: unitary={unitary}, hermitian={hermitian}")
    assert unitary and hermitian
vals, vecs = np.linalg.eigh(X)
print("eigenvalues of X:", vals)
assert np.allclose(vals, [-1, 1])
assert np.allclose(H @ Z @ H, X)                                    # HZH = X
assert np.allclose(H @ X @ H, Z)                                    # HXH = Z
s = np.array([np.sqrt(0.8), np.sqrt(0.2)], dtype=complex)
exp_z = np.vdot(s, Z @ s).real
print(f"<Z> on √0.8|0>+√0.2|1> = {exp_z:.2f}")
assert np.isclose(exp_z, 0.6)
spectral = sum(l * np.outer(vecs[:, k], vecs[:, k].conj()) for k, l in enumerate(vals))
assert np.allclose(spectral, X)                                     # A = Σ λ|v><v|

# ---------------------------------------------------------------- 00.4
section("00.4 Tensor products")
assert np.allclose(np.kron(ket1, ket0), [0, 0, 1, 0])               # |10> → index 2
for n in (1, 10, 20, 30):
    print(f"{n:>2} qubits → {2**n:>13,} amplitudes, {2**n * 16 / 1e9:.3g} GB")
bell = CNOT @ np.kron(H, I) @ np.kron(ket0, ket0)
print("Bell state:", bell.real)
assert np.allclose(bell, np.array([1, 0, 0, 1]) / np.sqrt(2))
assert np.isclose(np.linalg.det(bell.reshape(2, 2)), 0.5)           # entangled
assert np.isclose(np.linalg.det(np.kron(plus, plus).reshape(2, 2)), 0)  # product
assert reduce(np.kron, [ket0] * 5).shape == (32,)

# ---------------------------------------------------------------- 00.5
section("00.5 Probability & Born rule")
probs = np.abs(plus) ** 2
shots = rng.choice([0, 1], size=1000, p=probs)
z_est = np.mean(1 - 2 * shots)
print(f"counts={np.bincount(shots)}, <Z> ≈ {z_est:.3f} ± {np.sqrt((1 - z_est**2) / 1000):.3f}")
assert np.allclose(np.abs(H @ H @ ket0) ** 2, [1, 0])               # interference
for N in (100, 1000, 10000):
    est = [np.mean(1 - 2 * rng.choice([0, 1], size=N, p=probs)) for _ in range(300)]
    print(f"N={N:>6}: std of <Z> estimate = {np.std(est):.4f}  (theory {1/np.sqrt(N):.4f})")


# ---------------------------------------------------------------- 00.6 hands-on
section("00.6 Hands-on: 1-qubit state-vector simulator")


class Qubit:
    """Minimal 1-qubit simulator: state vector + gates + sampling."""

    def __init__(self):
        self.state = ket0.copy()

    def apply(self, gate):
        self.state = gate @ self.state
        return self

    def probs(self):
        return np.abs(self.state) ** 2

    def expect(self, obs):
        return np.vdot(self.state, obs @ self.state).real

    def measure(self, shots=1000):
        return np.bincount(rng.choice([0, 1], size=shots, p=self.probs()), minlength=2)


def rz(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)


for phi in (0, np.pi / 2, np.pi):
    q = Qubit().apply(H).apply(rz(phi)).apply(H)
    print(f"H·P({phi:.2f})·H|0> → P = {q.probs()}, <Z> = {q.expect(Z):+.2f}, shots = {q.measure()}")

print("\nAll checks passed ✅")
