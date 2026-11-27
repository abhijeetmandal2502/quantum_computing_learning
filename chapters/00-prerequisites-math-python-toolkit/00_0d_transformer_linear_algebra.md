# 00.0d The Linear Algebra of Transformers — every step, every shape rule

> **Why it matters:** a Transformer (GPT, LLaMA, BERT, Claude) is ~99% matrix multiplication plus three non-linear steps (softmax, the activation function, LayerNorm). If you can track **shapes** through it, you understand it. Several QML proposals (quantum attention, quantum kernels) reuse exactly these pieces, so this is the bridge to Chapter 11.

Prereqs: [00.0b Linear algebra](00_0b_linear_algebra_basics.md) (incl. §7b transformation rules) · [00.0c Activations](00_0c_activation_functions.md) · symbols in [00.0a](00_0a_symbols_cheatsheet.md)

---

## 0. The one shape rule that runs everything

$$(m \times n)\cdot(n \times p) = (m \times p)$$

Inner sizes must match; they "cancel". Every bug in a Transformer implementation is a violation of this line.

**Running example sizes** (tiny, so you can follow by hand):

| Symbol | Meaning | Tiny example | GPT-2 small |
|---|---|---|---|
| $n$ | number of tokens in the sequence | 4 | up to 1024 |
| $d$ | model (embedding) width, $d_{\text{model}}$ | 8 | 768 |
| $h$ | number of attention heads | 2 | 12 |
| $d_k = d/h$ | width of one head | 4 | 64 |
| $d_{ff}$ | feed-forward hidden width ($\approx 4d$) | 32 | 3072 |
| $V$ | vocabulary size | 10 | 50,257 |
| $L$ | number of layers (blocks) | 2 | 12 |

## 1. The pipeline at a glance

```
token ids ──► Embedding ──► + Position ──► [ Block × L ] ──► LayerNorm ──► Unembed ──► softmax ──► next-token probs
  (n)         X: (n×d)                       each block:                    logits: (n×V)        (n×V), rows sum to 1
                                             x = x + Attention(LN(x))
                                             x = x + FFN(LN(x))
```

Each row of $X$ is one token's vector. The shape $(n\times d)$ **never changes** through the blocks — that's what lets us stack them and add residuals.

## 2. Embedding = a matrix lookup (one-hot × matrix)

Embedding matrix $E \in \mathbb{R}^{V\times d}$ (one row per vocabulary word).
Token id 3 as a one-hot row $e_3 = (0,0,0,1,0,\dots)$, shape $(1\times V)$:
$$e_3\,E = \text{row 3 of } E \qquad (1\times V)(V\times d) = (1\times d)$$
In practice code just indexes `E[token_ids]` — same result, no multiplication. Stack $n$ tokens → $X \in \mathbb{R}^{n\times d}$.

**Positions:** add a position matrix $P \in \mathbb{R}^{n\times d}$: $X \leftarrow X + P$ (element-wise add, same shapes). Modern LLMs use **RoPE** instead: it multiplies Q and K by **rotation matrices** — the same 2-D rotations from 00.0b §7, one per pair of dimensions.

## 3. Self-attention, step by step

### 3.1 Project to queries, keys, values (three linear maps)
$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V \qquad (n\times d)(d\times d_k) = (n\times d_k)$$
- **Query** = "what am I looking for?" · **Key** = "what do I contain?" · **Value** = "what do I hand over if chosen?"
- These are plain linear transformations (§7b rules hold).

### 3.2 Scores = every pairwise dot product
$$S = \frac{QK^T}{\sqrt{d_k}} \qquad (n\times d_k)(d_k\times n) = (n\times n)$$
- $S_{ij} = q_i\cdot k_j / \sqrt{d_k}$ = how much token $i$ should look at token $j$.
- Note the **transpose**: $K^T$ flips $(n\times d_k)$ into $(d_k\times n)$ so the shapes match.
- **Why divide by $\sqrt{d_k}$?** A dot product of $d_k$ random entries (each variance 1) has variance $d_k$. Dividing by $\sqrt{d_k}$ brings it back to variance 1, so softmax doesn't saturate (become one-hot with near-zero gradients — the vanishing problem from 00.0c).

### 3.3 Causal mask (GPT-style decoders)
A token must not see the future. Add $-\infty$ above the diagonal:
$$S_{ij} \leftarrow -\infty \ \text{ for } j > i \quad\Rightarrow\quad e^{-\infty} = 0 \text{ after softmax}$$

### 3.4 Softmax, row by row → attention weights
$$A = \operatorname{softmax}_{\text{row}}(S) \qquad (n\times n), \quad \text{each row sums to 1}$$
Non-linear step #1.

### 3.5 Weighted average of values
$$\text{Out} = A\,V \qquad (n\times n)(n\times d_k) = (n\times d_k)$$
Row $i$ of the output $= \sum_j A_{ij}\, v_j$ — a **linear combination** of value vectors with weights that sum to 1 (a convex combination). Same idea as superposition $\alpha|0\rangle + \beta|1\rangle$ — but with weights that sum to 1, not squared magnitudes.

**All together** (the famous formula):
$$\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

## 4. Worked example by hand (3 tokens, $d = d_k = 2$, $W_Q = W_K = W_V = I$)

$$X = \begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}\ \begin{matrix}\leftarrow\text{"the"}\\ \leftarrow\text{"cat"}\\ \leftarrow\text{"sat"}\end{matrix}\qquad Q = K = V = X$$

**Scores** $S = XX^T/\sqrt2$:
$$XX^T = \begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix} \Rightarrow S = \begin{pmatrix}0.707&0&0.707\\0&0.707&0.707\\0.707&0.707&1.414\end{pmatrix}$$

**Softmax each row:** row 3 → $e^{0.707} = 2.028$, $e^{1.414} = 4.113$; sum $= 8.169$
$$A = \begin{pmatrix}0.401&0.198&0.401\\0.198&0.401&0.401\\0.248&0.248&0.503\end{pmatrix}$$

**Output** $AV$, row 3 $= 0.248(1,0) + 0.248(0,1) + 0.503(1,1) = (0.752, 0.752)$
$$AV = \begin{pmatrix}0.802&0.599\\0.599&0.802\\0.752&0.752\end{pmatrix}$$

**With a causal mask:** "the" can only see itself → row 1 of A $= (1, 0, 0)$; "cat" sees the first two → $(0.330, 0.670, 0)$; "sat" sees all → unchanged.

(Verified in [`code/00_0d_transformer_attention.py`](code/00_0d_transformer_attention.py).)

## 5. Multi-head attention

Run $h$ attention heads in parallel, each with its own $W_Q^{(i)}, W_K^{(i)}, W_V^{(i)} \in \mathbb{R}^{d\times d_k}$, then:
$$\operatorname{MultiHead}(X) = \operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\,W_O$$
$$\underbrace{(n\times d_k)\ \times h}_{\text{concat}\ \to\ (n\times h d_k) = (n\times d)}\cdot\ \underbrace{W_O}_{(d\times d)} = (n\times d)$$
In code it's one big matrix multiply plus a **reshape**: $(n\times d) \to (n\times h\times d_k) \to (h\times n\times d_k)$. Each head can learn a different "relationship" (syntax, coreference, position…).

## 6. Residual connection — the identity matrix at work

$$x \leftarrow x + \operatorname{Attention}(\operatorname{LN}(x))$$
- Requires both sides to have the **same shape** $(n\times d)$ — which is why every sub-layer maps $d \to d$.
- Gradient of $x + f(x)$ w.r.t. $x$ is $I + f'(x)$: the $I$ gives gradients a highway through deep stacks (fixes vanishing gradients).

## 7. LayerNorm — normalise each token's vector

For one token vector $x \in \mathbb{R}^d$:
$$\mu = \frac1d\sum_k x_k,\qquad \sigma^2 = \frac1d\sum_k (x_k - \mu)^2,\qquad \operatorname{LN}(x) = \gamma\odot\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
- Non-linear step #2 (divides by its own std).
- $\gamma, \beta \in \mathbb{R}^d$ are learned; $\odot$ = element-wise; $\epsilon \approx 10^{-5}$ avoids dividing by zero.
- LLaMA uses **RMSNorm**: skip $\mu$ and $\beta$, divide by $\sqrt{\frac1d\sum x_k^2}$.
- ⚛️ Compare: quantum states are always normalised to $\|\psi\| = 1$ — LayerNorm is a (looser) cousin.

## 8. Feed-forward network (FFN / MLP)

Applied to **each token independently**:
$$\operatorname{FFN}(x) = \operatorname{GELU}(xW_1 + b_1)\,W_2 + b_2$$
$$(n\times d)(d\times d_{ff}) = (n\times d_{ff}) \xrightarrow{\text{GELU}} (n\times d_{ff})(d_{ff}\times d) = (n\times d)$$
- Expand to $4d$, bend with the activation (non-linear step #3), project back to $d$.
- LLaMA-style **SwiGLU**: $\big(\operatorname{SiLU}(xW_1)\odot xW_3\big)W_2$ — three matrices, element-wise gate.
- This is where most parameters (and most "knowledge") live.

## 9. Output: unembedding + softmax

$$\text{logits} = h_{\text{final}}\,W_U \qquad (n\times d)(d\times V) = (n\times V)$$
Often $W_U = E^T$ ("weight tying": the same embedding matrix, transposed). Then:
$$p(\text{next token}) = \operatorname{softmax}(\text{logits}/T) \quad (T = \text{temperature})$$

## 10. Shape tracker — the whole block on one page

| Step | Operation | Shape in → out |
|---|---|---|
| Embed | `E[ids]` | $(n) \to (n\times d)$ |
| Q, K, V | $XW_Q$, $XW_K$, $XW_V$ (per head) | $(n\times d) \to (n\times d_k)$ |
| Scores | $QK^T/\sqrt{d_k}$ | $\to (n\times n)$ |
| Mask + softmax | row-wise | $(n\times n) \to (n\times n)$ |
| Mix values | $AV$ | $\to (n\times d_k)$ |
| Concat heads + $W_O$ | | $(n\times h d_k) \to (n\times d)$ |
| Residual | $x + \cdot$ | $(n\times d)$ |
| FFN up | $xW_1$ | $(n\times d) \to (n\times 4d)$ |
| Activation | GELU / SiLU | same |
| FFN down | $\cdot\,W_2$ | $(n\times 4d) \to (n\times d)$ |
| Residual | $x + \cdot$ | $(n\times d)$ |
| Unembed | $hW_U$ | $(n\times d) \to (n\times V)$ |

## 11. Counting parameters and compute (pure linear algebra)

Per block (ignoring small biases/norms):
- Attention: $W_Q, W_K, W_V, W_O$ → $4d^2$
- FFN: $W_1$ $(d\times4d)$ + $W_2$ $(4d\times d)$ → $8d^2$
- **Total ≈ $12d^2$ per layer**

GPT-2 small: $12 \times 12 \times 768^2 \approx 85\text{M}$ + embeddings $50{,}257\times768 \approx 38.6\text{M}$ + positions $1024\times768 \approx 0.8\text{M}$ → **≈ 124M** ✓ (matches the published size).

Compute: a matrix multiply $(m\times n)(n\times p)$ costs $\approx 2mnp$ FLOPs. Attention scores cost $\mathcal{O}(n^2 d)$ — **quadratic in sequence length**, the reason long context is expensive (and why KV-caching and FlashAttention exist).

## 12. Which steps are linear? (apply the §7b rules)

| Step | Linear? |
|---|---|
| Embedding lookup, $W_Q, W_K, W_V, W_O$, $W_1, W_2$, unembed | ✅ linear (matrices); with biases → affine |
| $QK^T$ | ❌ **bilinear**: linear in Q for fixed K and vice versa, but both depend on X → quadratic in X |
| Softmax | ❌ |
| GELU / SiLU | ❌ |
| LayerNorm | ❌ |
| Residual add | ✅ |

So a Transformer = linear maps glued by 3 kinds of non-linearity + one bilinear (dot-product) interaction.

## 13. ⚛️ Bridges to quantum computing

| Transformer idea | Quantum counterpart | Where |
|---|---|---|
| dot product $q\cdot k$ = similarity | inner product $\langle\varphi\|\psi\rangle$, fidelity $\|\langle\varphi\|\psi\rangle\|^2$ | 00.2, Ch 10 (quantum kernels) |
| softmax → probabilities | Born rule $\|c_x\|^2$ → probabilities | 00.5 |
| RoPE = rotation matrices | $R_z(\theta)$ phase rotations | 00.3, Ch 03 |
| normalisation (LayerNorm) | states always have $\|\psi\| = 1$ | 00.2 |
| FFN activation | none possible — linear circuits; measurement adds non-linearity | 00.0c §6 |
| weight matrices $W$ (any shape) | gates must be **square & unitary** ($2^n \times 2^n$) | 00.3 |
| quantum attention / quantum transformers | active research; **no proven practical advantage yet** — loading data and reading out results usually erase the speed-up | Ch 11 |

Also useful: tensor networks (Chapter 12) compress big Transformer weight matrices by factoring them — linear algebra again.

## 14. Code (minimal NumPy attention)

```python
import numpy as np

def softmax(S):
    S = S - S.max(axis=-1, keepdims=True)          # numerical stability
    e = np.exp(S)
    return e / e.sum(axis=-1, keepdims=True)

def attention(X, Wq, Wk, Wv, causal=False):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv                # (n,d)(d,dk) -> (n,dk)
    S = Q @ K.T / np.sqrt(K.shape[-1])              # (n,dk)(dk,n) -> (n,n)
    if causal:
        S = np.where(np.triu(np.ones_like(S), k=1) == 1, -np.inf, S)
    A = softmax(S)                                  # rows sum to 1
    return A @ V, A                                 # (n,n)(n,dk) -> (n,dk)

X = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)   # "the", "cat", "sat"
I = np.eye(2)
out, A = attention(X, I, I, I)
print(np.round(A, 3))      # [[0.401 0.198 0.401] [0.198 0.401 0.401] [0.248 0.248 0.503]]
print(np.round(out, 3))    # [[0.802 0.599] [0.599 0.802] [0.752 0.752]]
```

Full version with multi-head, LayerNorm, FFN and shape asserts: [`code/00_0d_transformer_attention.py`](code/00_0d_transformer_attention.py)

## 15. Gotchas

- Forgetting $K^T$ (or transposing the wrong axis in batched code: use `K.transpose(-2, -1)`, not `.T`, when there's a batch dimension).
- Softmax over the wrong axis — it must be over **keys** (last axis), so each query's row sums to 1.
- Masking with −1e9 breaks in float16 (its max magnitude is ≈ 65,504). Use `torch.finfo(dtype).min`; and never mask a whole row, or softmax gives NaN.
- $d$ must be divisible by $h$.
- Residual adds silently broadcast if shapes are off by a dimension — assert shapes.

## 16. Practice

1. $n = 10$, $d = 512$, $h = 8$. Shapes of $Q$ per head, $S$, and the final concat?
2. Why does $S$ have shape $(n\times n)$ no matter how big $d$ is?
3. Parameters per block for $d = 4096$ (LLaMA-7B-ish width, ignore SwiGLU's extra matrix)?
4. If $d_k = 64$ and you forget the $\sqrt{d_k}$, how much bigger is the typical score spread?
5. Is $f(X) = XW_Q (XW_K)^T$ linear in $X$? Test with $X \to 2X$.

<details><summary>Answers</summary>

1. $d_k = 64$; $Q$: $(10\times64)$; $S$: $(10\times10)$; concat: $(10\times512)$
2. It's all-pairs token similarity: $(n\times d_k)(d_k\times n)$ — the $d_k$ cancels.
3. $12 \times 4096^2 \approx 201\text{M}$ per layer (×32 layers ≈ 6.4B, plus embeddings → ~7B ✓)
4. Standard deviation is $\sqrt{64} = 8\times$ bigger → softmax becomes nearly one-hot.
5. No: $f(2X) = 4f(X) \neq 2f(X)$ — it's quadratic (bilinear in Q and K).

</details>

---
⬅️ [00.0c Activations](00_0c_activation_functions.md) · ➡️ [00.1 Complex numbers](00_1_complex_numbers.md) · 🏠 [Chapter index](notes.md)
