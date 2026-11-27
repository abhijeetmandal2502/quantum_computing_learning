# 00.4 Tensor (Kronecker) Products

> **Why it matters for QC:** this is how you combine qubits. n qubits need a vector of **2ⁿ** complex numbers — that exponential growth is both the source of quantum computing's power and why simulating it classically gets impossible. It's also where entanglement comes from.

---

## 1. Combining two qubits

Two qubits $|a\rangle = (a_0, a_1)$ and $|b\rangle = (b_0, b_1)$ combine as:

$$|a\rangle\otimes|b\rangle = \begin{pmatrix}a_0\\a_1\end{pmatrix}\otimes\begin{pmatrix}b_0\\b_1\end{pmatrix} = \begin{pmatrix}a_0 b_0\\ a_0 b_1\\ a_1 b_0\\ a_1 b_1\end{pmatrix}$$

**Recipe:** take each entry of the left vector and multiply it by the *whole* right vector, then stack.

Shorthand: $|a\rangle\otimes|b\rangle = |a\rangle|b\rangle = |ab\rangle$.

## 2. The 2-qubit basis

$$|00\rangle = \begin{pmatrix}1\\0\\0\\0\end{pmatrix},\ |01\rangle = \begin{pmatrix}0\\1\\0\\0\end{pmatrix},\ |10\rangle = \begin{pmatrix}0\\0\\1\\0\end{pmatrix},\ |11\rangle = \begin{pmatrix}0\\0\\0\\1\end{pmatrix}$$

The position of the 1 is the **binary number** of the label: |10⟩ → index 2.

A general 2-qubit state has 4 amplitudes:
$$|\psi\rangle = c_{00}|00\rangle + c_{01}|01\rangle + c_{10}|10\rangle + c_{11}|11\rangle, \qquad \sum|c|^2 = 1$$

## 3. Why 2ⁿ

| Qubits | Amplitudes | Memory (complex128, 16 B each) |
|---|---|---|
| 1 | 2 | 32 B |
| 10 | 1,024 | 16 KB |
| 30 | ~1.07 billion | 16 GB |
| 40 | ~1.1 trillion | 16 TB |
| 50 | ~1.1 × 10¹⁵ | 16 PB |

Each extra qubit **doubles** the state. That's why state-vector simulators top out around 40–50 qubits, even on supercomputers. (Tensor-network simulators push further for low-entanglement circuits — Chapter 12.)

Careful with the hype: 2ⁿ amplitudes ≠ 2ⁿ answers you can read out. Measurement gives just n bits. Algorithms must use **interference** to pile probability onto the right answer.

## 4. Tensor products of matrices (gates on multi-qubit systems)

$$A\otimes B = \begin{pmatrix}a_{00}B & a_{01}B\\ a_{10}B & a_{11}B\end{pmatrix}$$

Apply gate $A$ to qubit 1 and $B$ to qubit 2 at the same time: $(A\otimes B)(|a\rangle\otimes|b\rangle) = A|a\rangle\otimes B|b\rangle$.

"Do nothing" on a qubit = identity: H on the first qubit only is $H\otimes I$.

Some gates **can't** be split into $A\otimes B$ — e.g. CNOT:

$$\text{CNOT} = \begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&0&1\\0&0&1&0\end{pmatrix}$$

(flip the second qubit only if the first is 1). These are the gates that create entanglement.

## 5. Separable vs entangled (preview of Chapter 04)

- **Separable (product) state:** can be written as $|a\rangle\otimes|b\rangle$. Example: $|0\rangle\otimes|+\rangle = \tfrac{1}{\sqrt2}(|00\rangle + |01\rangle)$.
- **Entangled state:** cannot. Example, Bell state:
$$|\Phi^+\rangle = \tfrac{1}{\sqrt2}(|00\rangle + |11\rangle)$$

**Quick test for 2 qubits:** write amplitudes as a 2×2 grid $\begin{pmatrix}c_{00}&c_{01}\\c_{10}&c_{11}\end{pmatrix}$. Product state ⟺ determinant $c_{00}c_{11} - c_{01}c_{10} = 0$.
For $|\Phi^+\rangle$: $\tfrac12 - 0 \ne 0$ → entangled.

**Recipe for a Bell state:** $|00\rangle \xrightarrow{H\otimes I} \tfrac{1}{\sqrt2}(|00\rangle + |10\rangle) \xrightarrow{\text{CNOT}} \tfrac{1}{\sqrt2}(|00\rangle + |11\rangle)$.

## 6. Code

```python
import numpy as np
from functools import reduce

ket0 = np.array([1, 0], dtype=complex)
ket1 = np.array([0, 1], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
I = np.eye(2, dtype=complex)
CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)

print(np.kron(ket1, ket0))                    # |10> → [0,0,1,0]

# n-qubit |00...0>
n = 5
state = reduce(np.kron, [ket0] * n)
print(state.shape)                            # (32,) = 2**5

# Bell state
bell = CNOT @ np.kron(H, I) @ np.kron(ket0, ket0)
print(np.round(bell, 3))                      # [0.707, 0, 0, 0.707]

# entanglement test via determinant
grid = bell.reshape(2, 2)
print(np.linalg.det(grid))                    # 0.5 → entangled
print(np.linalg.det(np.kron(ket0, (ket0+ket1)/np.sqrt(2)).reshape(2, 2)))  # 0 → product
```

## 7. Gotchas

- **Order matters:** $|0\rangle\otimes|1\rangle \ne |1\rangle\otimes|0\rangle$.
- **Qiskit is little-endian:** it writes qubit 0 as the **rightmost** bit, so Qiskit's `|01⟩` means qubit 0 = 1. Textbooks (and this repo's notes) use qubit 0 = leftmost. This trips up everyone once.
- `np.kron` ≠ `np.outer`: kron gives a flat 4-vector for two 2-vectors; outer gives a 2×2 matrix.
- Don't build big $2^n\times2^n$ matrices with kron for many qubits — memory explodes. Real simulators apply gates locally.

## 8. Practice

1. Compute $|+\rangle\otimes|1\rangle$.
2. How many amplitudes does a 20-qubit state have?
3. Is $\tfrac12(|00\rangle + |01\rangle + |10\rangle + |11\rangle)$ entangled?
4. Is $\tfrac{1}{\sqrt2}(|01\rangle - |10\rangle)$ entangled?

<details><summary>Answers</summary>

1. $\tfrac{1}{\sqrt2}(0, 1, 0, 1) = \tfrac{1}{\sqrt2}(|01\rangle + |11\rangle)$
2. $2^{20} = 1{,}048{,}576$
3. No: det $= \tfrac14 - \tfrac14 = 0$. It's $|+\rangle\otimes|+\rangle$.
4. Yes: det $= 0 - (\tfrac{1}{\sqrt2})(-\tfrac{1}{\sqrt2}) = \tfrac12 \ne 0$. (It's the Bell state $|\Psi^-\rangle$.)

</details>

---
⬅️ [00.3 Matrices](00_3_matrices_unitary_hermitian.md) · ➡️ [00.5 Probability & Born rule](00_5_probability_born_rule.md)
