# 00.1 Complex Numbers

> **Why it matters for QC:** every qubit amplitude is a complex number. Its *size* sets a probability, and its *angle* (phase) decides how amplitudes interfere. Interference is the engine of every quantum algorithm.

---

## 1. The idea from first principles

A real number is a point on a line. A complex number is a point on a **plane**:

$$z = a + bi, \qquad i^2 = -1$$

- `a` = real part, `Re(z)` → x-axis
- `b` = imaginary part, `Im(z)` → y-axis

Think of it as a 2-D vector with one extra rule for multiplication. That rule is what gives complex numbers rotation built in.

```
        Im
        │      • z = 3 + 4i
        │     /
      4 │    /  r = |z| = 5
        │   /
        │  / θ ≈ 53.13°
        │ /____________ Re
             3
```

## 2. Two ways to write the same number

| Form | Looks like | Best for |
|---|---|---|
| **Rectangular** | $a + bi$ | Adding and subtracting |
| **Polar** | $r(\cos\theta + i\sin\theta)$ | Multiplying, seeing rotation |
| **Exponential** | $re^{i\theta}$ | Everything in QC |

Converting between them:

$$r = |z| = \sqrt{a^2 + b^2}, \qquad \theta = \arg(z) = \operatorname{atan2}(b, a)$$
$$a = r\cos\theta, \qquad b = r\sin\theta$$

## 3. Euler's formula — the key line of this chapter

$$e^{i\theta} = \cos\theta + i\sin\theta$$

- $e^{i\theta}$ is always a point on the **unit circle** (length 1), at angle θ.
- So $re^{i\theta}$ = "go to angle θ, then stretch by r".
- Landmarks: $e^{i0}=1$, $e^{i\pi/2}=i$, $e^{i\pi}=-1$, $e^{i3\pi/2}=-i$, $e^{i2\pi}=1$.

**Multiplication = rotate + scale:**

$$r_1e^{i\theta_1}\cdot r_2e^{i\theta_2} = (r_1r_2)\,e^{i(\theta_1+\theta_2)}$$

Multiply lengths, **add angles**. Multiplying by $e^{i\theta}$ just rotates by θ without changing the length. Quantum phase gates (S, T, Rz) are exactly this.

## 4. Conjugate and modulus

**Conjugate** — flip across the real axis:

$$z^* = \bar z = a - bi = re^{-i\theta}$$

**Modulus squared** — the most-used formula in quantum computing:

$$|z|^2 = z\,z^* = a^2 + b^2 = r^2$$

It is always real and ≥ 0. In QC, **probability = |amplitude|²**, computed exactly like this.

Useful rules:
- $(z_1 z_2)^* = z_1^* z_2^*$
- $|z_1 z_2| = |z_1|\,|z_2|$
- $|e^{i\theta}| = 1$ for every θ
- $\dfrac{1}{z} = \dfrac{z^*}{|z|^2}$

## 5. Phase: global vs relative (preview of Chapter 02)

- **Global phase:** multiply the *whole* state by $e^{i\varphi}$. Every $|amplitude|^2$ stays the same (since $|e^{i\varphi}|=1$), so it is physically **undetectable**.
- **Relative phase:** a phase *difference between* amplitudes. It does **not** change probabilities directly, but changes how amplitudes **interfere** when they later combine.

Tiny interference demo:

$$\tfrac{1}{2} + \tfrac{1}{2} = 1 \quad(\text{same phase, constructive})$$
$$\tfrac{1}{2} + \tfrac{1}{2}e^{i\pi} = \tfrac12 - \tfrac12 = 0 \quad(\text{opposite phase, destructive})$$

Same sizes, different phase → completely different outcome. Grover's and Shor's algorithms are built on this.

## 6. Code

```python
import numpy as np

z = 3 + 4j                      # Python uses j for i
print(z.real, z.imag)           # 3.0 4.0
print(abs(z))                   # modulus r = 5.0
print(np.angle(z))              # θ in radians ≈ 0.9273
print(np.conj(z))               # (3-4j)
print(z * np.conj(z))           # (25+0j) = |z|^2

# Euler's formula
theta = np.pi / 3
print(np.exp(1j * theta), np.cos(theta) + 1j * np.sin(theta))   # identical

# multiplying by e^{iθ} rotates without changing length
w = z * np.exp(1j * np.pi / 2)
print(w, abs(w))                # (-4+3j) 5.0  → rotated 90°

# global phase does not change probability
amp = 0.6 + 0.8j
print(abs(amp)**2, abs(np.exp(1j * 1.234) * amp)**2)   # both 1.0
```

Full runnable version: [`code/00_math_toolkit.py`](code/00_math_toolkit.py)

## 7. Gotchas

- `abs(z)**2` is the probability, **not** `z**2`. `(0.6+0.8j)**2` is complex and meaningless as a probability.
- `np.angle` returns radians in (−π, π]. Use `np.degrees` only for display.
- Use `atan2(b, a)`, not `atan(b/a)`: plain atan gets the quadrant wrong when a < 0.
- Phase is periodic: θ and θ + 2π are the same point.

## 8. Practice (answers below)

1. Write $z = 1 + i$ in exponential form.
2. Compute $|2 - 3i|^2$.
3. What is $i \cdot e^{i\pi/4}$ in exponential form?
4. Show $|e^{i\theta}|^2 = 1$ using the conjugate.
5. If an amplitude is $\tfrac{1}{\sqrt2}e^{i\pi/3}$, what's its probability?

<details><summary>Answers</summary>

1. $r=\sqrt2,\ \theta=\pi/4 \Rightarrow \sqrt2\,e^{i\pi/4}$
2. $4 + 9 = 13$
3. $i = e^{i\pi/2}$, so the product is $e^{i3\pi/4}$
4. $e^{i\theta}e^{-i\theta} = e^0 = 1$
5. $|1/\sqrt2|^2 = 1/2$ — the phase doesn't change it

</details>

---
⬅️ [Chapter index](notes.md) · ➡️ [00.2 Vectors & inner products](00_2_vectors_inner_products.md)
