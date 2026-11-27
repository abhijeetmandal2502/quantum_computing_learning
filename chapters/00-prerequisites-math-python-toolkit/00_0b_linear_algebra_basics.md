# 00.0b Linear Algebra from Zero — scalars, vectors, matrices

> **Why it matters:** linear algebra is the shared language of ML **and** quantum computing.
> 🤖 A neural-network layer is `y = W·x + b`. ⚛️ A quantum gate is `|ψ'⟩ = U·|ψ⟩`. Same operation — matrix times vector.
> This file uses **real numbers only**. Complex numbers are added in 00.1–00.3.

Symbols unclear? → [00.0a Symbols cheat-sheet](00_0a_symbols_cheatsheet.md)

---

## 1. Scalar — just one number

A **scalar** is a single number: $5$, $-0.3$, $\pi$. Written in lowercase italic: $a, \lambda, \eta$.

🤖 learning rate $\eta = 0.001$ · ⚛️ rotation angle $\theta = \pi/2$

## 2. Vector — an ordered list of numbers

$$v = \begin{pmatrix} 3 \\ 4 \end{pmatrix} \quad\text{(column vector, 2 entries, } v \in \mathbb{R}^2)$$

Two ways to picture it:
1. **A list of features:** (height, weight), or a word embedding with 768 numbers.
2. **An arrow** from the origin to the point (3, 4).

```
 y
 4 ┤        • (3,4)
   │      ↗
   │    ↗
   │  ↗
 0 ┼──────────── x
   0        3
```

- $v_k$ = the k-th entry: here $v_1 = 3$, $v_2 = 4$.
- **Dimension** = how many entries ($\mathbb{R}^2$, $\mathbb{R}^{768}$, …).
- Row vector: $v^T = (3, 4)$ — same numbers, written sideways (T = transpose).

🤖 an image of 28×28 pixels → a vector in $\mathbb{R}^{784}$ · ⚛️ a qubit → a vector in $\mathbb{C}^2$

## 3. Vector operations

### 3.1 Addition — entry by entry (tip-to-tail arrows)
$$\begin{pmatrix}1\\2\end{pmatrix} + \begin{pmatrix}3\\1\end{pmatrix} = \begin{pmatrix}4\\3\end{pmatrix}$$
Only vectors of the **same size** can be added.

### 3.2 Scalar multiplication — stretch or flip
$$2\begin{pmatrix}1\\2\end{pmatrix} = \begin{pmatrix}2\\4\end{pmatrix}, \qquad -1\cdot v \text{ flips the arrow}$$

### 3.3 Linear combination — the most important idea
Scale some vectors, then add them:
$$a\,u + b\,v$$
e.g. $3\begin{pmatrix}1\\0\end{pmatrix} + 4\begin{pmatrix}0\\1\end{pmatrix} = \begin{pmatrix}3\\4\end{pmatrix}$

⚛️ A qubit is exactly a linear combination: $\alpha|0\rangle + \beta|1\rangle$ (superposition = linear combination!)

### 3.4 Dot product — two vectors in, one number out
Multiply matching entries, then add:
$$u\cdot v = \sum_{k} u_k v_k$$
$$\begin{pmatrix}1\\2\\3\end{pmatrix}\cdot\begin{pmatrix}4\\5\\6\end{pmatrix} = 1\cdot4 + 2\cdot5 + 3\cdot6 = 4 + 10 + 18 = 32$$

What it tells you:
- **> 0** → pointing roughly the same way
- **= 0** → perpendicular (**orthogonal**)
- **< 0** → pointing roughly opposite

🤖 a neuron computes $w\cdot x + b$; attention scores are dot products $q\cdot k$ · ⚛️ the inner product $\langle\varphi|\psi\rangle$ is a dot product (with conjugation).

### 3.5 Norm (length)
$$\|v\| = \sqrt{v\cdot v} = \sqrt{\sum_k v_k^2}, \qquad \left\|\begin{pmatrix}3\\4\end{pmatrix}\right\| = \sqrt{9+16} = 5$$
(It's Pythagoras.)

### 3.6 Unit vector & normalising
A **unit vector** has length 1. Make one by dividing by the length:
$$\hat v = \frac{v}{\|v\|} = \frac{1}{5}\begin{pmatrix}3\\4\end{pmatrix} = \begin{pmatrix}0.6\\0.8\end{pmatrix}$$

⚛️ Every valid quantum state is a unit vector. · 🤖 Embeddings are often normalised before similarity search.

### 3.7 Angle between vectors → cosine similarity
$$\cos\theta = \frac{u\cdot v}{\|u\|\,\|v\|}$$
🤖 This *is* cosine similarity used in RAG / vector search (1 = same direction, 0 = unrelated, −1 = opposite).

## 4. Matrix — a grid of numbers

$$A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix} \quad \text{shape } 2\times3 \text{ (2 rows, 3 columns)}$$

- $A_{ij}$ = row $i$, column $j$: here $A_{12} = 2$, $A_{23} = 6$.
- Shape is always **rows × columns**.
- A vector is just a matrix with one column ($n\times1$).

Picture a matrix as **a machine that transforms vectors** (rotate, stretch, project, mix features).

## 5. Matrix operations

### 5.1 Add / scale — entry by entry (same shape only)
$$\begin{pmatrix}1&2\\3&4\end{pmatrix} + \begin{pmatrix}1&0\\0&1\end{pmatrix} = \begin{pmatrix}2&2\\3&5\end{pmatrix}$$

### 5.2 Transpose $A^T$ — rows become columns
$$\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix}^T = \begin{pmatrix}1&4\\2&5\\3&6\end{pmatrix} \quad (2\times3 \to 3\times2)$$

### 5.3 Matrix × vector — THE core operation
**View 1 — row dot products:** each output entry = (a row of A) · v
$$\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}5\\6\end{pmatrix} = \begin{pmatrix}1\cdot5 + 2\cdot6\\ 3\cdot5 + 4\cdot6\end{pmatrix} = \begin{pmatrix}17\\39\end{pmatrix}$$

**View 2 — mix the columns:** output = $v_1\cdot$(column 1) $+\ v_2\cdot$(column 2)
$$5\begin{pmatrix}1\\3\end{pmatrix} + 6\begin{pmatrix}2\\4\end{pmatrix} = \begin{pmatrix}17\\39\end{pmatrix}$$

View 2 tells you **where the basis vectors land**: column 1 is where $(1,0)$ goes, column 2 is where $(0,1)$ goes. That's how you read any gate matrix: column $k$ = what happens to $|k\rangle$.

**Shape rule:** $(m\times n)\cdot(n\times1) = (m\times1)$ — inner sizes must match.

🤖 Dense layer: $W \in \mathbb{R}^{4\times3}$ turns 3 input features into 4 outputs.
⚛️ Gate: $X = \begin{pmatrix}0&1\\1&0\end{pmatrix}$, so $X|0\rangle$ = column 1 = $|1\rangle$.

### 5.4 Matrix × matrix — doing transformations in sequence
$$(AB)_{ij} = \text{(row } i \text{ of } A) \cdot (\text{column } j \text{ of } B)$$
$$\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}0&1\\1&0\end{pmatrix} = \begin{pmatrix}2&1\\4&3\end{pmatrix}$$

- Shape rule: $(m\times n)(n\times p) = (m\times p)$.
- **Order matters:** $AB \neq BA$ usually. ($BA$ above swaps the *rows* instead: $\begin{pmatrix}3&4\\1&2\end{pmatrix}$.)
- $ABv$ means "apply B first, then A" (right to left).

### 5.5 Element-wise (Hadamard) product $\odot$ — NOT matrix multiplication
$$\begin{pmatrix}1&2\\3&4\end{pmatrix}\odot\begin{pmatrix}5&6\\7&8\end{pmatrix} = \begin{pmatrix}5&12\\21&32\end{pmatrix}$$
🤖 Used in LSTM/GRU gates and SwiGLU. NumPy: `A * B` is element-wise, `A @ B` is matrix multiplication.

## 6. Special matrices

| Matrix | Looks like | Property | 🤖 / ⚛️ use |
|---|---|---|---|
| **Identity** $I$ | $\begin{pmatrix}1&0\\0&1\end{pmatrix}$ | $Iv = v$ (does nothing) | residual connections $x + f(x)$; "idle" qubit |
| **Zero** $0$ | all zeros | $0v = 0$ | initialising biases |
| **Diagonal** | non-zeros only on diagonal | scales each axis separately | feature scaling; Z gate $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$ |
| **Symmetric** | $A^T = A$ | real eigenvalues | covariance matrix (PCA); real Hermitian |
| **Inverse** $A^{-1}$ | | $A^{-1}A = I$ (undo) | solving $Ax=b$; every gate is invertible |
| **Orthogonal** | $Q^TQ = I$ | rotation/reflection, keeps lengths | weight init; the real version of **unitary** |

## 7. Matrices as geometry (try these in the infographic)

| Transformation | Matrix | Effect on (1, 0) and (0, 1) |
|---|---|---|
| Scale ×2 | $\begin{pmatrix}2&0\\0&2\end{pmatrix}$ | both double |
| Rotate by θ | $\begin{pmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{pmatrix}$ | turn by θ, lengths kept |
| Reflect across x-axis | $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$ | flips y — this is the **Z gate** |
| Swap axes | $\begin{pmatrix}0&1\\1&0\end{pmatrix}$ | swaps x and y — this is the **X gate** |
| Shear | $\begin{pmatrix}1&1\\0&1\end{pmatrix}$ | slants the grid (changes lengths → not a valid gate) |
| Project onto x | $\begin{pmatrix}1&0\\0&0\end{pmatrix}$ | kills y — this is $\|0\rangle\langle0\|$, a measurement projector |

⚛️ The $R_y(\theta)$ gate is a rotation matrix with angle $\theta/2$:
$R_y(\theta) = \begin{pmatrix}\cos\frac\theta2 & -\sin\frac\theta2\\ \sin\frac\theta2 & \cos\frac\theta2\end{pmatrix}$ — that's why the infographic's qubit uses $\cos(\theta/2), \sin(\theta/2)$.

## 7b. Linear transformation rules — what makes a map "linear"

A **transformation** $T$ takes a vector in and gives a vector out. It is **linear** if it obeys exactly two rules:

| Rule | Formula | In words |
|---|---|---|
| 1. Additivity | $T(u + v) = T(u) + T(v)$ | transforming a sum = summing the transforms |
| 2. Homogeneity (scaling) | $T(c\,v) = c\,T(v)$ | scaling before = scaling after |

Both together = the **superposition rule**:
$$T(a\,u + b\,v) = a\,T(u) + b\,T(v)$$

### What follows from the two rules
1. **Zero stays zero:** $T(0) = 0$. (Quick test: if $T(0) \neq 0$, it's not linear.)
2. **Grid lines stay straight, parallel and evenly spaced** — that's the picture of "linear" in the infographic.
3. **Every linear map on $\mathbb{R}^n$ is a matrix**, and the matrix is built from where the basis vectors go:
$$A = \Big[\ T(e_1)\ \Big|\ T(e_2)\ \Big|\ \cdots\ \Big] \quad (\text{column } k = T(e_k))$$
So you only need to know what $T$ does to the basis vectors — linearity gives you everything else.
4. **Doing two maps in a row = multiplying their matrices:** $T_2(T_1(v)) = (A_2A_1)v$ — rightmost happens first.
5. **Undo exists only if no information is lost:** $T^{-1}$ exists $\Leftrightarrow \det A \neq 0$.

### Linear or not? (classic exam questions)

| Map | Linear? | Why |
|---|---|---|
| $f(x) = 3x$ | ✅ | both rules hold |
| $f(x) = 3x + 1$ | ❌ (it's **affine**) | $f(0) = 1 \neq 0$ |
| $f(v) = Wv$ | ✅ | any matrix |
| $f(v) = Wv + b$ (a neural layer) | ❌ affine | bias shifts the origin |
| rotation, reflection, projection | ✅ | all are matrices |
| $f(x) = x^2$ | ❌ | $f(2\cdot1) = 4 \neq 2f(1) = 2$ |
| $\operatorname{ReLU}(x)$ | ❌ | $\operatorname{ReLU}(-1) = 0 \neq -\operatorname{ReLU}(1) = -1$ |
| softmax, LayerNorm | ❌ | exponentials / division by std |
| a quantum gate $U$ | ✅ | always a matrix |
| measurement probability $\|\langle x\|\psi\rangle\|^2$ | ❌ | it's a square |

🤖 Trick: an affine map $Wx + b$ can be made linear by adding a constant 1 to the input: $\begin{pmatrix}W & b\end{pmatrix}\begin{pmatrix}x\\1\end{pmatrix}$ ("bias trick").

### Matrix algebra rules (the ones you'll use daily)

| Rule | Formula | Note |
|---|---|---|
| Associative | $(AB)C = A(BC)$ | lets you pre-multiply a whole circuit / chain of layers |
| Distributive | $A(B + C) = AB + AC$ | |
| **NOT commutative** | $AB \neq BA$ in general | order of gates / layers matters |
| Identity | $AI = IA = A$ | |
| Scalars commute | $A(cB) = c\,AB$ | |
| Transpose of product | $(AB)^T = B^TA^T$ | order **reverses** |
| Inverse of product | $(AB)^{-1} = B^{-1}A^{-1}$ | order reverses ("socks and shoes") |
| Dagger of product | $(AB)^\dagger = B^\dagger A^\dagger$ | ⚛️ undoing a circuit = daggers in reverse order |
| Determinant of product | $\det(AB) = \det A\cdot\det B$ | area factors multiply |
| Shapes | $(m\times n)(n\times p) = (m\times p)$ | inner sizes must match |

### ⚛️ Why linearity is a big deal in quantum computing
- **Superposition principle:** $U(\alpha|0\rangle + \beta|1\rangle) = \alpha\,U|0\rangle + \beta\,U|1\rangle$. Know a gate on $|0\rangle$ and $|1\rangle$ and you know it on every state.
- A gate acting on a superposition of $2^n$ basis states processes all of them in one step (but you still need interference to read out a useful answer — 00.4).
- **No-cloning theorem** (Chapter 04) follows directly from linearity: a copy machine $|\psi\rangle \mapsto |\psi\rangle|\psi\rangle$ would have to be non-linear.
- Quantum circuits can never add an activation function — non-linearity only enters through measurement (00.0c §6).

## 8. Determinant — how much area changes

For a 2×2: $\det\begin{pmatrix}a&b\\c&d\end{pmatrix} = ad - bc$

- $|\det|$ = how much the transformation scales area (rotation: 1, scale ×2: 4).
- $\det = 0$ → squashes space flat → **not invertible** (information lost).
- Negative → flips orientation (mirror).

⚛️ We used it in 00.4 to test entanglement: $c_{00}c_{11} - c_{01}c_{10}$ is a determinant.

## 9. Eigenvectors — preview (full version in 00.3)

$$Av = \lambda v$$
An eigenvector is a direction the matrix **only stretches** (by λ), never turns.
$\begin{pmatrix}2&0\\0&3\end{pmatrix}$: x-axis stretched by 2, y-axis by 3 → eigenvalues 2, 3.

🤖 PCA = eigenvectors of the covariance matrix · ⚛️ measurement results = eigenvalues of the observable.

## 10. Where each concept is used — summary map

| Concept | 🤖 In ML / AI | ⚛️ In quantum computing |
|---|---|---|
| Vector | features, embeddings, logits | state $\|\psi\rangle$ |
| Linear combination | weighted sum in a neuron | superposition $\alpha\|0\rangle + \beta\|1\rangle$ |
| Dot product | neuron, attention $QK^T$, similarity | inner product $\langle\varphi\|\psi\rangle$ |
| Norm / normalise | LayerNorm, embedding normalisation | states must have length 1 |
| Matrix × vector | dense layer $Wx + b$ | applying a gate $U\|\psi\rangle$ |
| Matrix × matrix | stacking layers, batch processing | circuits (gate sequences) |
| Transpose / dagger | backprop uses $W^T$ | inverse gate $U^\dagger$ |
| Orthogonal / unitary | stable deep nets, rotations | every gate is unitary |
| Element-wise $\odot$ | gates in LSTM, SwiGLU | (rare) |
| Tensor product $\otimes$ | (rare: Kronecker-factored layers) | combining qubits |
| Eigen-decomposition | PCA, spectral clustering | measurement outcomes, Hamiltonians |

## 11. Code

```python
import numpy as np

v = np.array([3, 4])
print(np.linalg.norm(v))          # 5.0
print(v / np.linalg.norm(v))      # [0.6 0.8]

u, w = np.array([1, 2, 3]), np.array([4, 5, 6])
print(u @ w)                      # 32  (dot product)
cos_sim = (u @ w) / (np.linalg.norm(u) * np.linalg.norm(w))
print(round(cos_sim, 4))          # 0.9746

A = np.array([[1, 2], [3, 4]])
x = np.array([5, 6])
print(A @ x)                      # [17 39]          matrix × vector
print(5 * A[:, 0] + 6 * A[:, 1])  # [17 39]          "mix the columns" view
B = np.array([[0, 1], [1, 0]])
print(A @ B, B @ A, sep="\n")     # different → order matters
print(A * B)                      # element-wise ⊙, NOT matrix product
print(A.T)                        # transpose
print(np.linalg.det(A))           # -2.0
print(np.linalg.inv(A) @ A)       # identity (up to rounding)

theta = np.pi / 2
R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
print(np.round(R @ np.array([1, 0]), 3))   # [0. 1.]  rotated 90°

# a dense layer is just this:
W, b = np.random.default_rng(0).normal(size=(4, 3)), np.zeros(4)
x = np.array([0.5, -1.0, 2.0])
print((W @ x + b).shape)          # (4,)  3 features → 4 outputs
```

## 12. Gotchas

- **Shapes first.** Before any multiplication, check $(m\times n)(n\times p)$. 90% of NumPy/PyTorch bugs are shape bugs.
- `*` vs `@`: in NumPy/PyTorch `*` is element-wise, `@` is matrix multiplication.
- A 1-D NumPy array has no row/column orientation; `v.T` does nothing. Use `v.reshape(-1, 1)` for a column.
- $AB \neq BA$. In circuits, the first gate is the **rightmost** matrix.

## 13. Practice

1. $(2, -1, 0)\cdot(1, 3, 5) = ?$
2. Normalise $(1, 1)$.
3. $\begin{pmatrix}0&1\\1&0\end{pmatrix}\begin{pmatrix}7\\9\end{pmatrix} = ?$ Which gate is this?
4. Shape of $W x$ if $W$ is $128\times768$ and $x$ is $768\times1$?
5. $\det\begin{pmatrix}2&4\\1&2\end{pmatrix}$ — invertible?

<details><summary>Answers</summary>

1. $2 - 3 + 0 = -1$
2. $(1/\sqrt2, 1/\sqrt2) \approx (0.707, 0.707)$ — this is $|+\rangle$
3. $(9, 7)$ — the X (NOT) gate swaps the entries
4. $128\times1$
5. $4 - 4 = 0$ → not invertible (columns point the same way)

</details>

---
⬅️ [00.0a Symbols](00_0a_symbols_cheatsheet.md) · ➡️ [00.0c Activation functions](00_0c_activation_functions.md) · 🧠 [00.0d Linear algebra of Transformers](00_0d_transformer_linear_algebra.md)
