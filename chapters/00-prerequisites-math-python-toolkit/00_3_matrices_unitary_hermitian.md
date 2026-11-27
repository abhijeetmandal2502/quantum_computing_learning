# 00.3 Matrices — Unitary, Hermitian, Eigen-stuff

> **Why it matters for QC:** **gates are unitary matrices** (they change the state), **observables are Hermitian matrices** (they describe what you measure), and **measurement outcomes are eigenvalues**.

---

## 1. A matrix is a linear map on states

Applying a gate = matrix × vector:

$$|\psi'\rangle = U|\psi\rangle$$

Running gates in sequence = multiplying matrices **right to left**: circuit `A → B → C` is $C\,B\,A\,|\psi\rangle$.

**ML analogy:** like a weight matrix in a layer, but with no activation function — quantum evolution is purely linear.

## 2. The dagger (conjugate transpose)

$$U^\dagger = (U^T)^*$$

Transpose, then conjugate every entry. Rules: $(AB)^\dagger = B^\dagger A^\dagger$, $(U^\dagger)^\dagger = U$.

## 3. Unitary matrices → gates

$$U^\dagger U = U U^\dagger = I \quad\Longleftrightarrow\quad U^{-1} = U^\dagger$$

What this guarantees:
- **Preserves length:** $\|U\psi\| = \|\psi\|$ → probabilities still sum to 1.
- **Preserves inner products:** $\langle U\varphi|U\psi\rangle = \langle\varphi|\psi\rangle$ → it's a *rotation* of state space.
- **Reversible:** undo any gate by applying $U^\dagger$. (Measurement is the one non-reversible step.)
- Eigenvalues all have modulus 1: $\lambda = e^{i\theta}$.

The essential gates:

$$X=\begin{pmatrix}0&1\\1&0\end{pmatrix}\quad Y=\begin{pmatrix}0&-i\\i&0\end{pmatrix}\quad Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}\quad H=\tfrac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$$

- $X$: bit flip, $|0\rangle \leftrightarrow |1\rangle$ (the quantum NOT)
- $Z$: phase flip, $|1\rangle \to -|1\rangle$
- $H$: makes superposition, $|0\rangle \to |+\rangle$, $|1\rangle \to |-\rangle$; and $H^2 = I$
- Phase gate $R_z$-style: $\begin{pmatrix}1&0\\0&e^{i\theta}\end{pmatrix}$ — the complex-number rotation from 00.1, applied to the $|1\rangle$ amplitude only.

## 4. Hermitian matrices → observables

$$A^\dagger = A$$

- Diagonal entries are **real**; off-diagonal entries are conjugate pairs.
- **Eigenvalues are always real** → they can be measurement results (you can't read a complex number off a detector).
- Eigenvectors for different eigenvalues are **orthogonal** → they form a measurement basis.

X, Y, Z, H are *both* unitary and Hermitian — they can act as gates **and** as observables. That's special; most matrices are neither.

## 5. Eigenvalues & eigenvectors

$$A\,v = \lambda\, v$$

"$v$ is a direction that $A$ only stretches (by $\lambda$), never turns."

How to find them (2×2): solve $\det(A - \lambda I) = 0$.

Example, $Z$: already diagonal → eigenvalues $+1, -1$ with eigenvectors $|0\rangle, |1\rangle$.

Example, $X$: $\det\begin{pmatrix}-\lambda&1\\1&-\lambda\end{pmatrix} = \lambda^2 - 1 = 0 \Rightarrow \lambda = \pm1$, eigenvectors $|+\rangle$ (+1) and $|-\rangle$ (−1).

**The measurement rule (the reason this section exists):**
Measuring observable $A$ on state $|\psi\rangle$:
1. The result is always **one of A's eigenvalues** $\lambda_k$.
2. The probability is $|\langle v_k|\psi\rangle|^2$, where $v_k$ is the matching eigenvector.
3. The state jumps to $v_k$.

**Expectation value** (the average over many shots):

$$\langle A\rangle = \langle\psi|A|\psi\rangle = \sum_k \lambda_k\, P(\lambda_k)$$

Example: $\langle +|Z|+\rangle = (+1)\cdot\tfrac12 + (-1)\cdot\tfrac12 = 0$.

QML preview: a variational circuit's "output" is usually $\langle Z\rangle$ on some qubit, a number in $[-1, 1]$ — that's your model prediction / loss input (Chapters 08–10).

## 6. Spectral decomposition (ties it together)

Any Hermitian matrix can be rebuilt from its eigen-pairs:

$$A = \sum_k \lambda_k\, |v_k\rangle\langle v_k|$$

e.g. $Z = (+1)|0\rangle\langle0| + (-1)|1\rangle\langle1|$. Eigenvalues are the possible outcomes; the projectors $|v_k\rangle\langle v_k|$ are the measurement.

## 7. Code

```python
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
dag = lambda M: M.conj().T

ket0 = np.array([1, 0], dtype=complex)
plus = H @ ket0                               # |+>
print(plus)

print(np.allclose(dag(H) @ H, np.eye(2)))     # unitary? True
print(np.allclose(dag(Z), Z))                 # Hermitian? True

vals, vecs = np.linalg.eigh(X)                # eigh: for Hermitian matrices
print(vals)                                   # [-1.  1.]
print(vecs)                                   # columns = |->, |+> (up to sign)

print(np.vdot(plus, Z @ plus).real)           # <Z> on |+> = 0.0
print(np.vdot(ket0, Z @ ket0).real)           # <Z> on |0> = 1.0

# circuit H then Z then H  =  H Z H  (right-to-left)
print(np.round(H @ Z @ H, 10))                # equals X!
```

## 8. Gotchas

- **Order matters**: $AB \ne BA$ in general. Circuit order left→right = matrix order right→left.
- Use `np.linalg.eigh` for Hermitian matrices (real eigenvalues, orthonormal vectors). `eig` works but can return tiny imaginary noise.
- Eigenvectors are only defined up to a phase: NumPy may return $-|+\rangle$. Same physical state.
- Compare matrices with `np.allclose`, never `==` (floating-point error).

## 9. Practice

1. Verify $Y$ is unitary and Hermitian.
2. Find $Z$'s expectation on $|\psi\rangle = \sqrt{0.8}|0\rangle + \sqrt{0.2}|1\rangle$.
3. What is $HXH$?
4. Is $\begin{pmatrix}1&1\\0&1\end{pmatrix}$ a valid gate?

<details><summary>Answers</summary>

1. $Y^\dagger = Y$ and $Y^2 = I$, so $Y^\dagger Y = I$ ✓
2. $0.8 - 0.2 = 0.6$
3. $Z$ (Hadamard swaps the X and Z roles)
4. No — $U^\dagger U = \begin{pmatrix}1&1\\1&2\end{pmatrix} \ne I$. It changes vector lengths.

</details>

---
⬅️ [00.2 Vectors](00_2_vectors_inner_products.md) · ➡️ [00.4 Tensor products](00_4_tensor_products.md)
