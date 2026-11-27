"""Chapter 00.0 — Foundations: linear algebra basics + activation functions.

Checks every worked example from 00_0b_linear_algebra_basics.md and
00_0c_activation_functions.md, including the "quantum neuron".

    python 00_0_foundations.py
"""
from math import erf

import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)


def section(title):
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------- linear algebra
section("00.0b Vectors")
v = np.array([3.0, 4.0])
assert np.isclose(np.linalg.norm(v), 5)
assert np.allclose(v / np.linalg.norm(v), [0.6, 0.8])
u, w = np.array([1, 2, 3]), np.array([4, 5, 6])
assert u @ w == 32
cos_sim = (u @ w) / (np.linalg.norm(u) * np.linalg.norm(w))
print(f"dot = {u @ w}, cosine similarity = {cos_sim:.4f}")
assert np.isclose(cos_sim, 0.9746, atol=1e-4)
assert np.array([2, -1, 0]) @ np.array([1, 3, 5]) == -1           # practice 1

section("00.0b Matrices")
A = np.array([[1, 2], [3, 4]])
B = np.array([[0, 1], [1, 0]])
x = np.array([5, 6])
print("A @ x =", A @ x, "  (row view)")
print("5·col1 + 6·col2 =", 5 * A[:, 0] + 6 * A[:, 1], "  (column view)")
assert np.array_equal(A @ x, [17, 39])
assert np.array_equal(A @ B, [[2, 1], [4, 3]])
assert np.array_equal(B @ A, [[3, 4], [1, 2]])                    # AB != BA
assert np.array_equal(A * np.array([[5, 6], [7, 8]]), [[5, 12], [21, 32]])
assert np.isclose(np.linalg.det(A), -2)
assert np.allclose(np.linalg.inv(A) @ A, np.eye(2))
assert np.array_equal(B @ np.array([7, 9]), [9, 7])                # X gate swaps
assert np.isclose(np.linalg.det(np.array([[2, 4], [1, 2]])), 0)   # not invertible


def rot(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


assert np.allclose(rot(np.pi / 2) @ [1, 0], [0, 1])
assert np.isclose(np.linalg.det(rot(0.3)), 1)                      # rotation keeps area
W, b = rng.normal(size=(4, 3)), np.zeros(4)
print("dense layer output shape:", (W @ np.array([0.5, -1.0, 2.0]) + b).shape)

# ---------------------------------------------------------------- activations
section("00.0c Activation functions")
sigmoid = lambda z: 1 / (1 + np.exp(-z))
relu = lambda z: np.maximum(0, z)
leaky = lambda z, a=0.01: np.maximum(a * z, z)
gelu = lambda z: z * 0.5 * (1 + np.vectorize(erf)(z / np.sqrt(2)))
gelu_tanh = lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))
silu = lambda z: z * sigmoid(z)


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()


z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
for name, f in [("sigmoid", sigmoid), ("tanh", np.tanh), ("relu", relu),
                ("leaky", leaky), ("gelu", gelu), ("silu", silu)]:
    print(f"{name:8s}", f(z))

assert np.isclose(sigmoid(2), 0.881, atol=1e-3)
assert np.isclose(sigmoid(0) * (1 - sigmoid(0)), 0.25)              # max slope
assert np.allclose(np.tanh(z), 2 * sigmoid(2 * z) - 1)              # tanh identity
assert np.allclose(relu(np.array([-3, 0.5, 2])), [0, 0.5, 2])
grid = np.linspace(-5, 5, 20001)
assert np.allclose(gelu(grid), gelu_tanh(grid), atol=1e-3)          # tanh approximation
print(f"GELU min ≈ {gelu(grid).min():.3f}, SiLU min ≈ {silu(grid).min():.3f}")
assert np.isclose(gelu(grid).min(), -0.17, atol=0.005)
assert np.isclose(silu(grid).min(), -0.278, atol=0.005)
assert np.allclose(softmax([2, 1, 0]), [0.665, 0.245, 0.090], atol=1e-3)
assert np.allclose(softmax([0, 0]), [0.5, 0.5])
assert np.isfinite(softmax([1000, 999, 998])).all()
print("softmax T=1  :", softmax([2, 1, 0]))
print("softmax T=0.5:", softmax([2, 1, 0], T=0.5))

# numeric derivative check: sigmoid' = σ(1-σ), tanh' = 1 - tanh²
h = 1e-5
num = lambda f, x: (f(x + h) - f(x - h)) / (2 * h)
assert np.allclose(num(sigmoid, z), sigmoid(z) * (1 - sigmoid(z)), atol=1e-6)
assert np.allclose(num(np.tanh, z), 1 - np.tanh(z) ** 2, atol=1e-6)

section("Why activations matter")
W1, W2, xin = rng.normal(size=(4, 3)), rng.normal(size=(2, 4)), rng.normal(size=3)
collapsed = np.allclose(W2 @ (W1 @ xin), (W2 @ W1) @ xin)
print("two linear layers == one matrix:", collapsed)
assert collapsed
# XOR: a tiny hand-built ReLU network solves it; no single linear map can
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
h1 = relu(X @ np.array([[1, 1], [1, 1]]) + np.array([0, -1]))
xor = h1 @ np.array([1, -2])
print("ReLU network on XOR inputs →", xor)
assert np.array_equal(xor, [0, 1, 1, 0])

# ---------------------------------------------------------------- quantum neuron
section("Quantum neuron: Ry(x) → Ry(θ) → measure <Z>")


def ry(t):
    return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]])


Zop = np.diag([1, -1])
for x_in, theta in [(0.7, 0.4), (1.2, -0.3), (0.0, np.pi)]:
    psi = ry(theta) @ ry(x_in) @ np.array([1.0, 0.0])
    out = psi @ Zop @ psi
    print(f"x={x_in:+.2f}, θ={theta:+.2f}: <Z> = {out:+.4f}, cos(x+θ) = {np.cos(x_in + theta):+.4f}")
    assert np.isclose(out, np.cos(x_in + theta))

# parameter-shift rule gives the exact gradient
f = lambda t: np.cos(0.7 + t)
shift = 0.5 * (f(0.4 + np.pi / 2) - f(0.4 - np.pi / 2))
assert np.isclose(shift, -np.sin(0.7 + 0.4))
print(f"parameter-shift gradient = {shift:+.4f}  (exact -sin(x+θ) = {-np.sin(1.1):+.4f})")

print("\nAll foundation checks passed ✅")
