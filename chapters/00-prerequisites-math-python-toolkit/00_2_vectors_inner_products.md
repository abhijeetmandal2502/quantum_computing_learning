# 00.2 Vectors & Inner Products (+ bridge to Dirac notation)

> **Why it matters for QC:** a qubit's state *is* a 2-dimensional complex vector of length 1. Inner products tell you how much two states overlap, and that overlap gives measurement probabilities.

---

## 1. A qubit is a vector

$$|\psi\rangle = \begin{pmatrix}\alpha \\ \beta\end{pmatrix} = \alpha\begin{pmatrix}1\\0\end{pmatrix} + \beta\begin{pmatrix}0\\1\end{pmatrix}, \qquad \alpha, \beta \in \mathbb{C}$$

- $\alpha$ = amplitude of outcome 0, $\beta$ = amplitude of outcome 1.
- Constraint: $|\alpha|^2 + |\beta|^2 = 1$ (probabilities sum to 1).

**ML analogy:** like an embedding vector, except entries are complex and the vector must have length exactly 1.

## 2. The complex inner product (the "dot product with conjugation")

For real vectors, $u \cdot v = \sum u_k v_k$. For complex vectors you **conjugate the first one**:

$$\langle u, v\rangle = \sum_k u_k^*\, v_k = u^\dagger v$$

where $u^\dagger$ ("u-dagger") = conjugate transpose (turn the column into a row and conjugate every entry).

**Why conjugate?** So a vector's inner product with itself is a real, non-negative length:

$$\langle v, v\rangle = \sum_k |v_k|^2 \ \ge 0$$

Without the conjugate, $v = (1, i)$ would give $1 + i^2 = 0$ — a nonzero vector with "zero length". Nonsense.

Properties:
- $\langle u, v\rangle = \langle v, u\rangle^*$ (order matters: swapping conjugates the result)
- Linear in the second argument, conjugate-linear in the first.

## 3. Norm and normalisation

$$\|v\| = \sqrt{\langle v, v\rangle}$$

To **normalise** (turn any vector into a valid quantum state): divide by the norm.

$$v = \begin{pmatrix}1\\ i\end{pmatrix},\quad \|v\| = \sqrt{1+1} = \sqrt2 \ \Rightarrow\ |\psi\rangle = \frac{1}{\sqrt2}\begin{pmatrix}1\\ i\end{pmatrix}$$

## 4. Orthogonal and orthonormal bases

- **Orthogonal:** $\langle u, v\rangle = 0$ → perfectly distinguishable states.
- **Orthonormal basis:** every vector has norm 1 and every pair is orthogonal.

Bases you'll meet constantly:

| Name | Vectors | Dirac name |
|---|---|---|
| Computational (Z) | $(1,0),\ (0,1)$ | $\|0\rangle, \|1\rangle$ |
| Hadamard (X) | $\tfrac{1}{\sqrt2}(1,1),\ \tfrac{1}{\sqrt2}(1,-1)$ | $\|+\rangle, \|-\rangle$ |
| Circular (Y) | $\tfrac{1}{\sqrt2}(1,i),\ \tfrac{1}{\sqrt2}(1,-i)$ | $\|{+i}\rangle, \|{-i}\rangle$ |

**Expanding in a basis:** in an orthonormal basis $\{e_k\}$, the coefficient of $e_k$ is just $\langle e_k, v\rangle$:

$$v = \sum_k \langle e_k, v\rangle\, e_k$$

Change of basis = taking inner products. This is what "measuring in a different basis" does.

## 5. Outer product (preview of matrices)

$$u\,v^\dagger \quad (\text{column} \times \text{row} = \text{matrix})$$

$|0\rangle\langle 0| = \begin{pmatrix}1&0\\0&0\end{pmatrix}$ is a **projector**: it keeps the $|0\rangle$ part of a state and kills the rest. Measurement is built from projectors (Chapter 02).

---

## 6. Bridge → Dirac (bra-ket) notation (02.1–02.2)

Same maths, shorter notation:

| Linear algebra | Dirac | Read as |
|---|---|---|
| column vector $v$ | $\|v\rangle$ | "ket v" |
| $v^\dagger$ (conjugate row) | $\langle v\|$ | "bra v" |
| $u^\dagger v$ | $\langle u\|v\rangle$ | "bra-ket": inner product |
| $u v^\dagger$ | $\|u\rangle\langle v\|$ | outer product (a matrix) |

So a qubit state is:

$$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$$

and the amplitudes are just inner products: $\alpha = \langle 0|\psi\rangle$, $\beta = \langle 1|\psi\rangle$.

**Probability of getting outcome φ when measuring ψ:** $P = |\langle\varphi|\psi\rangle|^2$.

Example: $|\psi\rangle = |+\rangle$. Then $\langle 0|+\rangle = 1/\sqrt2 \Rightarrow P(0) = 1/2$. And $\langle +|+\rangle = 1 \Rightarrow$ measuring in the X basis gives "+" with certainty.

## 7. Code

```python
import numpy as np

ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
plus = (ket0 + ket1) / np.sqrt(2)

v = np.array([1, 1j])
print(np.dot(v, v))              # 0j      ← WRONG: no conjugate
print(np.vdot(v, v))             # (2+0j)  ← RIGHT: vdot conjugates the first argument

psi = v / np.linalg.norm(v)      # normalise
print(np.linalg.norm(psi))       # 1.0

print(np.vdot(ket0, plus))       # <0|+> = 0.707
print(abs(np.vdot(ket0, plus))**2)   # P(0) = 0.5
print(np.vdot(plus, (ket0 - ket1)/np.sqrt(2)))   # <+|-> = 0 → orthogonal

print(np.outer(ket0, ket0.conj()))   # |0><0| projector
```

## 8. Gotchas

- **`np.dot` does not conjugate.** Always use `np.vdot(u, v)` or `u.conj() @ v` for quantum inner products.
- $\langle u|v\rangle \ne \langle v|u\rangle$ in general — they are complex conjugates of each other. Their *magnitudes* are equal.
- A state and the same state times $e^{i\varphi}$ are the same physical state, even though the vectors differ.
- Orthogonal ≠ "at 90° on the Bloch sphere". $|0\rangle$ and $|1\rangle$ are orthogonal but sit at **opposite poles** (180°) of the Bloch sphere (Chapter 02).

## 9. Practice

1. Normalise $v = (3, 4i)$.
2. Compute $\langle 1|-\rangle$ and the probability of outcome 1 for $|-\rangle$.
3. Are $\tfrac{1}{\sqrt2}(1, i)$ and $\tfrac{1}{\sqrt2}(1, -i)$ orthogonal?
4. Write $|0\rangle$ in the $\{|+\rangle, |-\rangle\}$ basis.

<details><summary>Answers</summary>

1. $\|v\| = 5 \Rightarrow (0.6, 0.8i)$
2. $\langle 1|-\rangle = -1/\sqrt2$, probability $= 1/2$
3. $\tfrac12(1\cdot1 + (-i)(-i)) = \tfrac12(1 - 1) = 0$ → yes (note the conjugate on the first vector: $i^* = -i$)
4. $|0\rangle = \tfrac{1}{\sqrt2}(|+\rangle + |-\rangle)$

</details>

---
⬅️ [00.1 Complex numbers](00_1_complex_numbers.md) · ➡️ [00.3 Matrices](00_3_matrices_unitary_hermitian.md)
