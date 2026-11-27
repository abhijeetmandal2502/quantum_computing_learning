# 00.0c Activation Functions — the math, from very basic, and where each is used

> **Why it matters:** activation functions are the non-linear "bend" that lets neural networks learn anything interesting. Quantum circuits are **purely linear**, so QML has to get its non-linearity elsewhere (measurement, re-uploading). Understanding this is key to Chapters 08–10.

---

## 1. The tiny bits of math you need first

### 1.1 Functions
$f(x)$ = "a rule that takes x and gives back a number". $f(x) = 2x + 1 \Rightarrow f(3) = 7$.

### 1.2 The number e and exp
$e \approx 2.71828$. $\exp(x) = e^x$.

| x | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| $e^x$ | 0.135 | 0.368 | **1** | 2.718 | 7.389 |
| $e^{-x}$ | 7.389 | 2.718 | **1** | 0.368 | 0.135 |

- $e^x$ is always **positive**, grows fast for positive x, shrinks toward 0 for negative x.
- $e^{a+b} = e^a e^b$, $e^0 = 1$.

### 1.3 Natural log
$\ln x$ undoes exp: $\ln(e^x) = x$. Only defined for $x > 0$. Used in losses (cross-entropy $= -\ln p$).

### 1.4 Derivative = slope
$f'(x)$ = how fast $f$ changes when $x$ changes a tiny bit.
- $f(x) = x^2 \Rightarrow f'(x) = 2x$ (slope at $x=3$ is 6)
- $f(x) = e^x \Rightarrow f'(x) = e^x$
- constant → slope 0

Training needs derivatives: gradient descent moves weights **downhill** using slopes: $w \leftarrow w - \eta \frac{\partial L}{\partial w}$.

### 1.5 Chain rule (how backprop works)
If $y = f(g(x))$ then $\frac{dy}{dx} = f'(g(x))\cdot g'(x)$ — multiply slopes along the chain.
A deep network = a long chain → gradients are **products** of many activation slopes. If each slope is small (< 1), the product shrinks to ~0 → **vanishing gradients**.

## 2. The artificial neuron

$$z = w\cdot x + b = \sum_k w_k x_k + b \qquad \text{(linear part: dot product + bias)}$$
$$a = f(z) \qquad \text{(activation: the non-linear part)}$$

- $x$ = inputs, $w$ = weights, $b$ = bias (shift), $z$ = "pre-activation", $a$ = output.
- A layer does this for many neurons at once: $a = f(Wx + b)$, with $f$ applied **element-wise**.

## 3. Why we need activations at all

Stack two layers **without** activation:
$$W_2(W_1 x) = (W_2 W_1)\,x = W x$$
Two layers collapse into **one** matrix. 100 linear layers = still one linear layer. It can only draw straight lines / flat planes — it can't even learn XOR.

Add a non-linear $f$ between them: $W_2\, f(W_1 x)$ can no longer collapse. With enough neurons it can approximate any continuous function (universal approximation theorem).

## 4. The activation functions

### 4.1 Step (historical)
$$f(z) = \begin{cases}1 & z \ge 0\\ 0 & z < 0\end{cases}$$
- Range: {0, 1}. Derivative: 0 everywhere (undefined at 0) → **can't train with gradients**.
- Used in: the original perceptron (1958). Not used today; explains why smooth functions replaced it.

### 4.2 Sigmoid (logistic) σ
$$\sigma(z) = \frac{1}{1+e^{-z}}$$
- Range: $(0, 1)$ → reads like a **probability**. $\sigma(0) = 0.5$, $\sigma(\text{big}) \to 1$, $\sigma(\text{very negative}) \to 0$.
- Derivative: $\sigma'(z) = \sigma(z)\,(1-\sigma(z))$, max **0.25** at $z=0$.
- Step by step at $z = 2$: $e^{-2} = 0.135 \Rightarrow 1/(1.135) = 0.881$.
- ✅ Used in: **binary classification output** (spam / not spam), logistic regression, **LSTM/GRU gates** (how much to keep/forget), multi-label outputs.
- ❌ Problem: max slope 0.25 → in deep stacks gradients vanish; outputs not centred on 0.

### 4.3 Tanh
$$\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2\sigma(2z) - 1$$
- Range: $(-1, 1)$, centred at 0 ($\tanh(0) = 0$).
- Derivative: $1 - \tanh^2(z)$, max **1** at 0.
- ✅ Used in: RNN/LSTM cell state & hidden state, older MLPs, some normalised outputs.
- ❌ Still saturates (flat) for large |z| → vanishing gradients.

### 4.4 ReLU (Rectified Linear Unit)
$$\operatorname{ReLU}(z) = \max(0, z)$$
- Range: $[0, \infty)$. Derivative: 1 if $z>0$, 0 if $z<0$.
- Dead simple and fast; slope 1 for positives → **no vanishing** for the active part.
- ✅ Used in: default for CNNs (AlexNet, VGG, ResNet) and most MLP hidden layers.
- ❌ "Dying ReLU": a neuron stuck at $z<0$ always outputs 0 and gets zero gradient → never recovers.

### 4.5 Leaky ReLU / PReLU
$$f(z) = \max(\alpha z, z), \quad \alpha \approx 0.01$$
- Small slope for negatives → neurons can't fully die. PReLU learns α.
- ✅ Used in: GANs, some CNNs, when ReLU neurons are dying.

### 4.6 GELU (Gaussian Error Linear Unit)
$$\operatorname{GELU}(z) = z\cdot\Phi(z) \approx 0.5\,z\left(1 + \tanh\!\left[\sqrt{2/\pi}\,(z + 0.044715 z^3)\right]\right)$$
- $\Phi(z)$ = probability a standard normal value is ≤ z. Think: "pass z through, weighted by how likely it is to be positive".
- Smooth version of ReLU; slightly negative dip around $z \approx -0.75$.
- ✅ Used in: **Transformers** — BERT, GPT-2/GPT-3, ViT.

### 4.7 SiLU / Swish and SwiGLU
$$\operatorname{SiLU}(z) = z\cdot\sigma(z)$$
- Smooth, non-monotonic like GELU, very similar shape.
- **SwiGLU** (a gated variant): $\operatorname{SwiGLU}(x) = \operatorname{SiLU}(xW)\odot(xV)$ — one branch decides "how much", the other carries "what", multiplied element-wise ($\odot$).
- ✅ Used in: modern LLMs' feed-forward blocks — **LLaMA, Mistral, PaLM** use SwiGLU; EfficientNet uses Swish.

### 4.8 Softmax (whole-vector activation)
$$\operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$
- Turns a vector of scores ("logits") into **probabilities**: every output in (0, 1), all sum to 1.
- Step by step, $z = (2, 1, 0)$: $e^z = (7.389, 2.718, 1)$, sum $= 11.107$ → $(0.665, 0.245, 0.090)$.
- Temperature: $\operatorname{softmax}(z/T)$ — low T = confident/peaky, high T = flat/random (LLM sampling!).
- ✅ Used in: **multi-class output** layers (image classes, next-token prediction in every LLM), **attention weights** $\operatorname{softmax}(QK^T/\sqrt d)$.
- ⚠️ Numerically: compute with $z - \max(z)$ first to avoid overflow (same result).

### 4.9 Linear / identity
$f(z) = z$. ✅ Used in: **regression outputs** (predict a price, a temperature), and the final logits before softmax.

## 5. Cheat-sheet: which one, where

| Function | Formula | Range | Slope (derivative) | Typical place |
|---|---|---|---|---|
| Sigmoid | $\frac{1}{1+e^{-z}}$ | (0, 1) | $\sigma(1-\sigma)$ ≤ 0.25 | binary output, LSTM gates |
| Tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | (−1, 1) | $1 - \tanh^2$ ≤ 1 | RNN/LSTM states |
| ReLU | $\max(0,z)$ | [0, ∞) | 0 or 1 | CNN / MLP hidden layers |
| Leaky ReLU | $\max(0.01z, z)$ | (−∞, ∞) | 0.01 or 1 | GANs, fixing dead ReLUs |
| GELU | $z\,\Phi(z)$ | ≈[−0.17, ∞) | smooth | BERT, GPT, ViT |
| SiLU / SwiGLU | $z\,\sigma(z)$ | ≈[−0.28, ∞) | smooth | LLaMA, Mistral (FFN) |
| Softmax | $e^{z_k}/\sum e^{z_j}$ | (0,1), sums to 1 | Jacobian | multi-class output, attention |
| Linear | $z$ | (−∞, ∞) | 1 | regression output |

**Output-layer rule of thumb:** one yes/no → sigmoid · one of many classes → softmax · a number → linear.
**Hidden-layer rule of thumb:** ReLU for CNN/MLP, GELU/SwiGLU for Transformers.

## 6. ⚛️ Activation functions in quantum computing

### 6.1 Quantum circuits have NO activation
Every gate is a unitary matrix, so a whole circuit is just one big matrix: $U = U_L\cdots U_2U_1$. Exactly the "collapse" from §3 — and it's unavoidable, because quantum mechanics is linear.

### 6.2 So where does non-linearity come from in QML?

| Source | How it works | Chapter |
|---|---|---|
| **Data encoding** | inputs go in as **angles**: $R_y(x)$ contains $\cos(x/2), \sin(x/2)$ — non-linear in x | 09 |
| **Measurement (Born rule)** | $P = \|\text{amplitude}\|^2$ is a square → non-linear | 02, 10 |
| **Data re-uploading** | encode x several times between trainable layers → builds Fourier series in x | 09–10 |
| **Classical post-processing** | apply sigmoid/softmax to measured ⟨Z⟩ values | 10 |
| **Mid-circuit measurement** | measure & condition later gates on the result | 10–11 |

### 6.3 The "quantum neuron" — its activation is a cosine
One qubit, encode input with $R_y(x)$, add a trainable rotation $R_y(\theta)$, measure ⟨Z⟩:
$$|0\rangle \xrightarrow{R_y(x)} \xrightarrow{R_y(\theta)} \quad \Rightarrow \quad \langle Z\rangle = \cos(x + \theta)$$
- Output range $[-1, 1]$ — like **tanh**.
- The "activation" is a **cosine** of (input + weight). Stacking/re-uploading gives sums of sines and cosines → a **Fourier series** model. (That's the key theory result behind data re-uploading.)

### 6.4 Analogies to remember

| Classical ML | Quantum ML |
|---|---|
| $z = w\cdot x + b$ | rotation angle $= w x + \theta$ |
| activation $f(z)$ | $\cos$ / $\sin$ from rotations, then $\|\cdot\|^2$ |
| tanh output ∈ (−1, 1) | ⟨Z⟩ ∈ [−1, 1] |
| softmax → class probabilities | Born rule → bitstring probabilities ($\|c_x\|^2$, already sum to 1) |
| vanishing gradients | **barren plateaus** (gradients vanish exponentially with qubits) — Chapter 08 |
| backprop | **parameter-shift rule**: $\partial_\theta\langle Z\rangle = \tfrac12[f(\theta+\tfrac\pi2) - f(\theta-\tfrac\pi2)]$ — Chapter 08 |

## 7. Code

```python
import numpy as np
from math import erf

sigmoid = lambda z: 1 / (1 + np.exp(-z))
relu    = lambda z: np.maximum(0, z)
leaky   = lambda z, a=0.01: np.maximum(a * z, z)
gelu    = lambda z: z * 0.5 * (1 + np.vectorize(erf)(z / np.sqrt(2)))   # exact z·Φ(z)
silu    = lambda z: z * sigmoid(z)

def softmax(z, T=1.0):
    z = np.asarray(z) / T
    e = np.exp(z - z.max())        # subtract max for numerical stability
    return e / e.sum()

z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
for name, f in [("sigmoid", sigmoid), ("tanh", np.tanh), ("relu", relu),
                ("leaky", leaky), ("gelu", gelu), ("silu", silu)]:
    print(f"{name:8s}", np.round(f(z), 3))

print(softmax([2, 1, 0]))          # [0.665 0.245 0.09 ]
print(softmax([2, 1, 0], T=0.5))   # sharper
print(softmax([1000, 999, 998]))   # no overflow thanks to max-subtraction

# why activations matter: two linear layers collapse into one
rng = np.random.default_rng(0)
W1, W2, x = rng.normal(size=(4, 3)), rng.normal(size=(2, 4)), rng.normal(size=3)
print(np.allclose(W2 @ (W1 @ x), (W2 @ W1) @ x))   # True → no extra power

# quantum neuron: <Z> after Ry(x) then Ry(theta) on |0>
def ry(t):
    return np.array([[np.cos(t/2), -np.sin(t/2)], [np.sin(t/2), np.cos(t/2)]])
Z = np.diag([1, -1])
x_in, theta = 0.7, 0.4
psi = ry(theta) @ ry(x_in) @ np.array([1, 0])
print(psi @ Z @ psi, np.cos(x_in + theta))         # equal → activation is cos(x+θ)
```

Full runnable checks: [`code/00_0_foundations.py`](code/00_0_foundations.py)

## 8. Gotchas

- Sigmoid/tanh in deep hidden layers → vanishing gradients. Prefer ReLU/GELU there.
- Don't put softmax **and** use `CrossEntropyLoss` in PyTorch — that loss already applies (log-)softmax internally.
- Naive softmax overflows (`exp(1000)` = inf). Always subtract the max.
- "σ" can mean sigmoid, standard deviation, or a Pauli matrix — check the context.
- In QML, adding more qubits doesn't add non-linearity by itself — the circuit stays linear until you measure.

## 9. Practice

1. Compute $\sigma(0)$ and $\sigma'(0)$.
2. ReLU of $(-3, 0.5, 2)$?
3. Softmax of $(0, 0)$?
4. Why can't 10 stacked linear layers learn XOR?
5. A quantum neuron outputs $\cos(x+\theta)$. What θ makes the output $-\cos x$?

<details><summary>Answers</summary>

1. $\sigma(0) = 0.5$, $\sigma'(0) = 0.5\cdot0.5 = 0.25$
2. $(0, 0.5, 2)$
3. $(0.5, 0.5)$
4. They collapse into one matrix $W = W_{10}\cdots W_1$, which can only make a linear (straight) decision boundary; XOR needs a non-linear one.
5. $\theta = \pi$, since $\cos(x+\pi) = -\cos x$

</details>

---
⬅️ [00.0b Linear algebra](00_0b_linear_algebra_basics.md) · ➡️ [00.1 Complex numbers](00_1_complex_numbers.md) · 🏠 [Chapter index](notes.md)
