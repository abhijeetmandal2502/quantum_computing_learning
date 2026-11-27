# 00.5 Probability & the Born Rule

> **Why it matters for QC:** quantum computers don't hand you amplitudes — they hand you **samples**. Every result you'll ever get is a histogram of shots, and you estimate everything (expectations, gradients, kernels) from that sampling.

---

## 1. The Born rule

Measure $|\psi\rangle = \sum_x c_x|x\rangle$ in the computational basis:

$$P(x) = |c_x|^2 = |\langle x|\psi\rangle|^2$$

After the measurement, the state **collapses** to $|x\rangle$. Measuring again gives $x$ again.

**ML analogy:** amplitudes are like logits and the Born rule is like softmax — it turns them into a probability distribution. The difference: amplitudes can be negative/complex and **cancel each other out** before you square. Softmax inputs never cancel.

## 2. Worked example

$$|\psi\rangle = \tfrac{1}{2}|00\rangle + \tfrac{i}{2}|01\rangle - \tfrac{1}{2}|10\rangle + \tfrac{1}{2}|11\rangle$$

| Outcome | Amplitude | Probability |
|---|---|---|
| 00 | 1/2 | 0.25 |
| 01 | i/2 | 0.25 |
| 10 | −1/2 | 0.25 |
| 11 | 1/2 | 0.25 |

Uniform — even though the amplitudes differ in phase. The phases are invisible in *this* measurement but would matter after another gate.

## 3. Interference: why quantum ≠ just randomness

Start at $|0\rangle$, apply $H$, then $H$ again:

- After 1st H: $\tfrac{1}{\sqrt2}(|0\rangle + |1\rangle)$ → measuring now gives 50/50.
- After 2nd H: the two paths into $|1\rangle$ carry amplitudes $+\tfrac12$ and $-\tfrac12$ → they **cancel**. Paths into $|0\rangle$: $+\tfrac12 + \tfrac12 = 1$.

$$H H|0\rangle = |0\rangle \quad\text{(100\% outcome 0)}$$

A classical coin flipped twice is still 50/50. Quantum amplitudes interfere; classical probabilities only add.

## 4. Expectation, variance, sampling

For an observable with eigenvalues $\lambda_k$:

$$\langle A\rangle = \sum_k \lambda_k P(\lambda_k), \qquad \operatorname{Var}(A) = \langle A^2\rangle - \langle A\rangle^2$$

For $Z$ (outcomes ±1): $\langle Z\rangle = P(0) - P(1)$.

**From shots:** with $N$ shots and $n_0$ zeros, $\widehat{\langle Z\rangle} = (n_0 - n_1)/N$.

## 5. Shot noise — the cost of sampling

The estimate's standard error:

$$\text{SE} = \sqrt{\frac{\operatorname{Var}(Z)}{N}} = \sqrt{\frac{1 - \langle Z\rangle^2}{N}}$$

| Shots N | Error at ⟨Z⟩=0 |
|---|---|
| 100 | ±0.10 |
| 1,000 | ±0.032 |
| 10,000 | ±0.010 |

To halve the error you need **4× the shots**. This is a real cost in QML: every gradient step needs many circuit runs (Chapter 08), and on cloud hardware you pay per shot.

## 6. Distributions you'll see

- **Bernoulli:** one qubit measured once (0 or 1).
- **Binomial:** count of 1s over N shots.
- **Categorical:** n qubits → $2^n$ possible bitstrings. Quantum generative models (Born machines, Chapter 11) *are* learned categorical distributions defined by $|amplitude|^2$.
- **Comparing distributions:** total variation distance and KL divergence (from ML) are used to compare measured histograms vs ideal ones; *fidelity* $|\langle\varphi|\psi\rangle|^2$ compares states directly.

## 7. Code

```python
import numpy as np
rng = np.random.default_rng(42)

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
ket0 = np.array([1, 0], dtype=complex)

psi = H @ ket0
probs = np.abs(psi) ** 2                     # Born rule
print(probs)                                 # [0.5 0.5]

shots = rng.choice([0, 1], size=1000, p=probs)
print(np.bincount(shots))                    # ≈ [500, 500]

z_est = np.mean(1 - 2 * shots)               # map 0→+1, 1→-1
print(z_est, "±", np.sqrt((1 - z_est**2) / 1000))

print(np.abs(H @ H @ ket0) ** 2)             # [1, 0]  → interference

# shot-noise scaling
for N in (100, 1000, 10000):
    est = [np.mean(1 - 2*rng.choice([0,1], size=N, p=probs)) for _ in range(500)]
    print(N, np.std(est).round(4))           # ≈ 0.1, 0.032, 0.01
```

## 8. Gotchas

- Probabilities come from $|c|^2$, **not** $c$ — and never sum amplitudes' magnitudes to check normalisation; sum their squares.
- You can't learn a state's amplitudes from one shot. Reconstructing a full state (tomography) needs exponentially many measurements.
- Measuring destroys superposition — you can't "peek" mid-circuit without changing the result.
- Simulators can give exact probabilities (`shots=None` / statevector). Real hardware only gives samples. Benchmark with shots to be honest.

## 9. Practice

1. $|\psi\rangle = \tfrac{1}{\sqrt3}|0\rangle + \sqrt{\tfrac23}\,e^{i\pi/5}|1\rangle$. Find $P(0)$, $P(1)$ and $\langle Z\rangle$.
2. You measure 1000 shots: 720 zeros. Estimate $\langle Z\rangle$ and its error.
3. How many shots for ±0.005 precision at ⟨Z⟩ ≈ 0?

<details><summary>Answers</summary>

1. $P(0) = 1/3$, $P(1) = 2/3$, $\langle Z\rangle = -1/3$
2. $(720 - 280)/1000 = 0.44$; SE $= \sqrt{(1 - 0.1936)/1000} \approx 0.028$
3. $N = 1/0.005^2 = 40{,}000$

</details>

---

## ✅ Chapter 00 math checklist

You're ready for Chapters 01–02 if you can:
- [ ] convert $a+bi \leftrightarrow re^{i\theta}$ and explain why $|e^{i\theta}| = 1$
- [ ] compute a complex inner product (with the conjugate!) and normalise a vector
- [ ] check if a matrix is unitary / Hermitian and find a 2×2's eigenvalues
- [ ] build a 2-qubit state with `np.kron` and tell product from entangled
- [ ] turn amplitudes into probabilities and estimate ⟨Z⟩ from shots

---
⬅️ [00.4 Tensor products](00_4_tensor_products.md) · 🏠 [Chapter index](notes.md)
