"""Chapter 00.0d — The linear algebra of a Transformer block, in NumPy.

Checks: linear-transformation rules (00.0b §7b), the hand-worked attention
example, causal masking, multi-head shapes, a full pre-LN block, and the
12·d² parameter rule (GPT-2 small ≈ 124M).

    python 00_0d_transformer_attention.py
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)


def section(t):
    print(f"\n=== {t} ===")


# ------------------------------------------------ 00.0b §7b transformation rules
section("Linear transformation rules")
A, B, C = (rng.normal(size=(3, 3)) for _ in range(3))
u, v = rng.normal(size=3), rng.normal(size=3)
a, b = 2.5, -1.3
assert np.allclose(A @ (a * u + b * v), a * (A @ u) + b * (A @ v))     # superposition
assert np.allclose((A @ B) @ C, A @ (B @ C))                             # associative
assert not np.allclose(A @ B, B @ A)                                     # not commutative
assert np.allclose((A @ B).T, B.T @ A.T)                                 # transpose reverses
assert np.allclose(np.linalg.inv(A @ B), np.linalg.inv(B) @ np.linalg.inv(A))
assert np.isclose(np.linalg.det(A @ B), np.linalg.det(A) * np.linalg.det(B))
Uc = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
Vc = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
assert np.allclose((Uc @ Vc).conj().T, Vc.conj().T @ Uc.conj().T)        # dagger reverses
cols = np.column_stack([A @ e for e in np.eye(3)])
assert np.allclose(cols, A)                                              # column k = T(e_k)

relu = lambda x: np.maximum(0, x)
affine = lambda x: 3 * x + 1
print("ReLU(-1) =", relu(-1), " vs  -ReLU(1) =", -relu(1), " → not linear")
print("f(x)=3x+1: f(0) =", affine(0), " → affine, not linear")
W, bias = rng.normal(size=(2, 3)), rng.normal(size=2)
x = rng.normal(size=3)
assert np.allclose(np.hstack([W, bias[:, None]]) @ np.append(x, 1), W @ x + bias)  # bias trick
print("all matrix-algebra rules hold ✓")

# ------------------------------------------------ attention
def softmax(S):
    S = S - S.max(axis=-1, keepdims=True)
    e = np.exp(S)
    return e / e.sum(axis=-1, keepdims=True)


def attention(X, Wq, Wk, Wv, causal=False):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / np.sqrt(K.shape[-1])
    if causal:
        S = np.where(np.triu(np.ones_like(S), k=1) == 1, -np.inf, S)
    Aw = softmax(S)
    return Aw @ V, Aw


section("Worked example: 'the cat sat', W = I")
X = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
I2 = np.eye(2)
out, Aw = attention(X, I2, I2, I2)
print("A =\n", Aw, "\nAV =\n", out)
assert np.allclose(Aw, [[0.401, 0.198, 0.401], [0.198, 0.401, 0.401], [0.248, 0.248, 0.503]], atol=1e-3)
assert np.allclose(out, [[0.802, 0.599], [0.599, 0.802], [0.752, 0.752]], atol=1e-3)
assert np.allclose(Aw.sum(axis=1), 1)
out_c, Ac = attention(X, I2, I2, I2, causal=True)
print("causal A =\n", Ac)
assert np.allclose(Ac[0], [1, 0, 0]) and np.allclose(Ac[1], [0.330, 0.670, 0], atol=1e-3)
assert np.allclose(np.triu(Ac, k=1), 0)

# why scale by sqrt(d_k)
section("Why divide by √d_k")
for dk in (4, 64, 512):
    q, k = rng.normal(size=(5000, dk)), rng.normal(size=(5000, dk))
    raw = (q * k).sum(1)
    print(f"d_k={dk:>3}: std of q·k = {raw.std():6.2f} (≈√d_k={np.sqrt(dk):5.2f}),  after /√d_k = {(raw/np.sqrt(dk)).std():.2f}")

# ------------------------------------------------ multi-head + full block
section("Multi-head attention + full pre-LN block (n=4, d=8, h=2)")
n, d, h = 4, 8, 2
dk, dff = d // h, 4 * d
X = rng.normal(size=(n, d))


def layernorm(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta


def gelu(z):
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))


Wq, Wk, Wv, Wo = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
W1, W2 = rng.normal(size=(d, dff)) / np.sqrt(d), rng.normal(size=(dff, d)) / np.sqrt(dff)
g, be = np.ones(d), np.zeros(d)


def multihead(x):
    Q, K, V = x @ Wq, x @ Wk, x @ Wv                        # (n,d)
    split = lambda M: M.reshape(n, h, dk).transpose(1, 0, 2)  # (h,n,dk)
    Q, K, V = split(Q), split(K), split(V)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(dk)               # (h,n,n)
    S = np.where(np.triu(np.ones((n, n)), k=1) == 1, -np.inf, S)
    heads = softmax(S) @ V                                    # (h,n,dk)
    concat = heads.transpose(1, 0, 2).reshape(n, d)           # (n,d)
    print(f"  Q per head {Q.shape[1:]}, scores {S.shape}, heads {heads.shape}, concat {concat.shape}")
    return concat @ Wo


x = X + multihead(layernorm(X, g, be))
assert x.shape == (n, d)
ffn_hidden = gelu(layernorm(x, g, be) @ W1)
print(f"  FFN hidden {ffn_hidden.shape}")
x = x + ffn_hidden @ W2
assert x.shape == (n, d)
ln = layernorm(X, g, be)
assert np.allclose(ln.mean(-1), 0) and np.allclose(ln.std(-1), 1, atol=1e-3)
print("block output shape:", x.shape, "— same as input ✓")

# ------------------------------------------------ parameter count
section("Parameter count: 12·d² per layer")
d, L, V, ctx = 768, 12, 50257, 1024
blocks, emb, pos = 12 * d * d * L, V * d, ctx * d
total = blocks + emb + pos
print(f"GPT-2 small: blocks {blocks/1e6:.1f}M + embeddings {emb/1e6:.1f}M + positions {pos/1e6:.1f}M = {total/1e6:.1f}M")
assert 120e6 < total < 128e6

# quadratic attention check: f(2X) = 4 f(X)
f = lambda X: (X @ Wq) @ (X @ Wk).T
Xs = rng.normal(size=(4, 8))
assert np.allclose(f(2 * Xs), 4 * f(Xs))
print("QKᵀ is quadratic in X: f(2X) = 4·f(X) ✓")

print("\nAll transformer checks passed ✅")
