# 00.0a Symbols Cheat-Sheet — every symbol, in plain English

> Keep this open in a tab while reading any chapter. Each symbol has: **how to read it aloud**, **what it means**, a **tiny example**, and **where you'll meet it** (🤖 ML, ⚛️ quantum, or both).

---

## 1. Numbers and sets

| Symbol | Read as | Meaning | Example | Where |
|---|---|---|---|---|
| $\mathbb{N}$ | "naturals" | counting numbers 0, 1, 2, … | number of qubits $n \in \mathbb{N}$ | both |
| $\mathbb{Z}$ | "integers" | whole numbers incl. negatives | −3, 0, 7 | both |
| $\mathbb{R}$ | "reals" | every number on the number line | 3.14, −0.5 | 🤖 weights are real |
| $\mathbb{C}$ | "complex numbers" | numbers $a+bi$ | $0.6+0.8i$ | ⚛️ amplitudes are complex |
| $\mathbb{R}^n$ | "R-n" | list (vector) of n real numbers | $(1.2, -3, 0.5) \in \mathbb{R}^3$ | 🤖 embeddings |
| $\mathbb{C}^n$ | "C-n" | vector of n complex numbers | a qubit lives in $\mathbb{C}^2$ | ⚛️ |
| $\mathbb{R}^{m\times n}$ | "m-by-n real matrices" | grid with m rows, n columns | a weight matrix $W \in \mathbb{R}^{4\times3}$ | 🤖 |
| $\in$ | "is in / belongs to" | membership | $x \in \mathbb{R}$ = "x is a real number" | both |
| $\notin$ | "is not in" | not a member | $i \notin \mathbb{R}$ | both |
| $\subset$ | "is a subset of" | every element is also in | $\mathbb{R} \subset \mathbb{C}$ | both |
| $\{\ \}$ | "the set" | a collection | $\{\|0\rangle, \|1\rangle\}$ = a basis | both |
| $[a, b]$ | "closed interval a to b" | all numbers from a to b, ends included | $\langle Z\rangle \in [-1, 1]$ | both |
| $(a, b)$ | "open interval" | a to b, ends **excluded** | sigmoid output $\in (0, 1)$ | 🤖 |

## 2. Logic & "math grammar"

| Symbol | Read as | Meaning | Example |
|---|---|---|---|
| $=$ | "equals" | same value | $2+2=4$ |
| $:=$ or $\equiv$ | "is defined as" | a definition, not a fact to check | $\sigma(x) := \frac{1}{1+e^{-x}}$ |
| $\approx$ | "approximately" | close, not exact | $\pi \approx 3.14$ |
| $\neq$ | "not equal" | different | $AB \neq BA$ |
| $\propto$ | "proportional to" | equal up to a constant factor | error $\propto 1/\sqrt{N}$ |
| $\Rightarrow$ | "implies" | if left then right | $U^\dagger U = I \Rightarrow \|U\psi\| = \|\psi\|$ |
| $\Leftrightarrow$ | "if and only if" | both directions true | orthogonal $\Leftrightarrow \langle u\|v\rangle = 0$ |
| $\forall$ | "for all" | every case | $\forall\theta:\ \|e^{i\theta}\| = 1$ |
| $\exists$ | "there exists" | at least one | $\exists\, v \neq 0: Av = \lambda v$ |
| $\to$ | "maps to / goes to" | function direction or limit | $f: \mathbb{R} \to (0,1)$; $x \to \infty$ |
| $\mapsto$ | "is sent to" | what a function does to one input | $\|0\rangle \mapsto \|1\rangle$ under X |
| $\infty$ | "infinity" | unbounded | ReLU range $[0, \infty)$ |

## 3. Arithmetic & operators

| Symbol | Read as | Meaning | Example | Where |
|---|---|---|---|---|
| $\sum_{k=1}^{n} a_k$ | "sum of a-k from k=1 to n" | add up a list | $\sum_{k=1}^{3} k = 1+2+3 = 6$ | both (dot products, losses) |
| $\prod_{k=1}^{n} a_k$ | "product of…" | multiply a list | $\prod_{k=1}^{3} k = 6$ | both |
| $\sqrt{x}$ | "square root" | number that squares to x | $\sqrt{2} \approx 1.414$ | both ($\tfrac{1}{\sqrt2}$ everywhere in QC) |
| $\|x\|$ | "absolute value / modulus" | size, always ≥ 0 | $\|-3\| = 3$, $\|3+4i\| = 5$ | both |
| $\|x\|^2$ | "mod squared" | size squared | $\|0.6+0.8i\|^2 = 1$ | ⚛️ probability |
| $\|v\|$ or $\|\|v\|\|$ | "norm of v" | length of a vector | $\|(3,4)\| = 5$ | both |
| $e$ | "e" | Euler's number ≈ 2.71828 | $e^0 = 1$ | both |
| $\exp(x)$ | "exp of x" | same as $e^x$ | $\exp(1) \approx 2.718$ | 🤖 softmax, sigmoid |
| $\log x$ / $\ln x$ | "log / natural log" | inverse of exp: $\ln(e^x) = x$ | $\ln e = 1$ | 🤖 cross-entropy loss |
| $\max(a,b)$ | "max" | the larger one | ReLU $= \max(0, x)$ | 🤖 |
| $\arg\max_x f(x)$ | "arg-max" | the **input** that makes f largest | predicted class $= \arg\max_k p_k$ | 🤖 |
| $n!$ | "n factorial" | $n\cdot(n-1)\cdots1$ | $4! = 24$ | both (counting) |
| $\mod$ | "modulo" | remainder | $7 \bmod 3 = 1$ | ⚛️ Shor's algorithm |
| $\lfloor x\rfloor$, $\lceil x\rceil$ | "floor / ceiling" | round down / up | $\lfloor 2.7\rfloor = 2$ | both |
| $\mathcal{O}(n^2)$ | "big-O of n squared" | how cost grows | Grover: $\mathcal{O}(\sqrt N)$ | both |

## 4. Complex numbers (00.1)

| Symbol | Read as | Meaning | Example |
|---|---|---|---|
| $i$ (Python: `1j`) | "i" | $\sqrt{-1}$, so $i^2 = -1$ | $(2i)^2 = -4$ |
| $\operatorname{Re}(z)$, $\operatorname{Im}(z)$ | "real part / imaginary part" | the a and b in $a+bi$ | $\operatorname{Re}(3+4i) = 3$ |
| $z^*$ or $\bar z$ | "z star / z bar" | complex conjugate: flip sign of $i$ | $(3+4i)^* = 3-4i$ |
| $\arg(z)$ | "argument of z" | the angle (phase) of z | $\arg(i) = \pi/2$ |
| $e^{i\theta}$ | "e to the i theta" | unit-length complex number at angle θ | $e^{i\pi} = -1$ |
| $\pi$ | "pi" | 180° in radians | $\pi/2 = 90°$ |

## 5. Vectors & matrices (00.0b, 00.2, 00.3)

| Symbol | Read as | Meaning | Example | Where |
|---|---|---|---|---|
| $v$, $\vec v$, $\mathbf{v}$ | "vector v" | ordered list of numbers | $v = (1, 2)$ | both |
| $v_k$ | "v sub k" | the k-th entry | $v_2 = 2$ | both |
| $A$, $W$, $U$ | capital letter | a matrix | $W$ = weights, $U$ = gate | both |
| $a_{ij}$ or $A_{ij}$ | "a i j" | entry in row i, column j | $A_{12}$ = row 1, col 2 | both |
| $v^T$, $A^T$ | "v transpose" | flip rows ↔ columns | column → row | 🤖 |
| $A^*$ | "A conjugate" | conjugate every entry | | ⚛️ |
| $A^\dagger$ | "A dagger" | transpose **and** conjugate | gate inverse $U^{-1} = U^\dagger$ | ⚛️ |
| $A^{-1}$ | "A inverse" | undoes A: $A^{-1}A = I$ | | both |
| $I$ or $I_n$ | "identity" | do-nothing matrix (1s on diagonal) | $Iv = v$ | both |
| $u \cdot v$ | "u dot v" | dot product → one number | $(1,2)\cdot(3,4) = 11$ | 🤖 |
| $Av$, $AB$ | "A times v" | matrix multiplication | layer output $Wx$ | both |
| $\odot$ | "Hadamard / element-wise product" | multiply entry by entry | $(1,2)\odot(3,4) = (3,8)$ | 🤖 LSTM gates, GLU |
| $\otimes$ | "tensor (Kronecker) product" | combine spaces | $\|0\rangle\otimes\|1\rangle = \|01\rangle$ | ⚛️ |
| $\det(A)$ | "determinant" | area/volume scaling factor | $\det I = 1$ | both |
| $\operatorname{tr}(A)$ | "trace" | sum of diagonal entries | $\operatorname{tr}(I_2) = 2$ | ⚛️ density matrices |
| $\lambda$ | "lambda" | eigenvalue | $Av = \lambda v$ | both (PCA, measurement) |
| $\delta_{ij}$ | "Kronecker delta" | 1 if i = j else 0 | orthonormal: $\langle e_i\|e_j\rangle = \delta_{ij}$ | both |
| $\operatorname{span}\{\}$ | "span of" | all combinations of some vectors | | both |

## 6. Quantum notation (Dirac) (00.2 → 02)

| Symbol | Read as | Meaning | Example |
|---|---|---|---|
| $\|\psi\rangle$ | "ket psi" | a state = column vector | $\|0\rangle = (1,0)^T$ |
| $\langle\psi\|$ | "bra psi" | conjugate-transpose row of $\|\psi\rangle$ | $\langle 0\| = (1, 0)$ |
| $\langle\varphi\|\psi\rangle$ | "bra-ket phi psi" | inner product (overlap) → a number | $\langle 0\|1\rangle = 0$ |
| $\|\varphi\rangle\langle\psi\|$ | "ket-bra" | outer product → a matrix | $\|0\rangle\langle 0\|$ = projector |
| $\langle\psi\|A\|\psi\rangle$ or $\langle A\rangle$ | "expectation of A" | average measured value | $\langle Z\rangle \in [-1,1]$ |
| $\|0\rangle, \|1\rangle$ | "ket zero / ket one" | computational basis | |
| $\|+\rangle, \|-\rangle$ | "ket plus / minus" | $\tfrac{1}{\sqrt2}(\|0\rangle \pm \|1\rangle)$ | |
| $\|00\rangle$, $\|01\rangle$ | "ket zero-zero…" | 2-qubit basis | $\|10\rangle$ = index 2 |
| $\alpha, \beta$ | "alpha, beta" | the two amplitudes | $\alpha\|0\rangle + \beta\|1\rangle$ |
| $X, Y, Z$ or $\sigma_x, \sigma_y, \sigma_z$ | "Pauli X…" | Pauli gates / observables | |
| $H$ | "Hadamard" | superposition gate | ⚠️ also "Hamiltonian" in physics — check context |
| $R_x(\theta), R_y(\theta), R_z(\theta)$ | "R-x of theta" | rotation gates with a trainable angle | QML parameters |
| $\rho$ | "rho" | density matrix (handles noise/mixtures) | $\rho = \|\psi\rangle\langle\psi\|$ |
| $\mathcal{H}$ | "Hilbert space" | the space states live in | $\mathcal{H} = \mathbb{C}^{2^n}$ |
| $F$ | "fidelity" | how close two states are, $\|\langle\varphi\|\psi\rangle\|^2$ | 1 = identical |

## 7. Calculus, probability & ML

| Symbol | Read as | Meaning | Example | Where |
|---|---|---|---|---|
| $f(x)$ | "f of x" | a function applied to x | $f(x) = x^2$ | both |
| $f'(x)$ or $\frac{df}{dx}$ | "f prime / d f d x" | derivative: slope at x | $(x^2)' = 2x$ | 🤖 backprop |
| $\frac{\partial L}{\partial w}$ | "partial L partial w" | derivative w.r.t. one variable, others fixed | gradient of loss | both |
| $\nabla L$ | "nabla / grad L" | vector of all partial derivatives | $w \leftarrow w - \eta\nabla L$ | both |
| $\eta$ | "eta" | learning rate | 0.001 | both |
| $\leftarrow$ | "gets / is updated to" | assignment in an algorithm | | both |
| $\int$ | "integral" | continuous sum / area under curve | | both |
| $P(A)$ | "probability of A" | number in [0, 1] | $P(0) = \|\alpha\|^2$ | both |
| $P(A\|B)$ | "probability of A given B" | conditional probability | | 🤖 |
| $\mathbb{E}[X]$ | "expected value of X" | long-run average | $\mathbb{E}[Z] = \langle Z\rangle$ | both |
| $\operatorname{Var}(X)$, $\sigma^2$ | "variance" | spread of a random variable | shot noise | both |
| $\mu$ | "mu" | mean | | 🤖 |
| $\hat{y}$, $\hat\theta$ | "y-hat" | an **estimate** / prediction | $\hat{y} = f(x)$ | both |
| $\theta$ | "theta" | model parameters (ML) **or** an angle (QC) | $R_y(\theta)$ | both |
| $\sim$ | "is distributed as" | random draw from | $x \sim \mathcal{N}(0,1)$ | 🤖 |
| $\mathcal{N}(\mu, \sigma^2)$ | "normal distribution" | bell curve | | 🤖 |
| $\mathcal{L}$ or $L$ | "loss" | what training minimises | cross-entropy | both |

## 8. ⚠️ Same symbol, different meaning (read the context!)

| Symbol | Meaning A | Meaning B | Meaning C |
|---|---|---|---|
| $\sigma$ | sigmoid function (🤖) | standard deviation (stats) | Pauli matrix $\sigma_x$ (⚛️) |
| $H$ | Hadamard gate (⚛️) | Hamiltonian / energy operator (⚛️ physics) | entropy (info theory) |
| $\theta$ | model parameters (🤖) | rotation angle (⚛️) | Bloch-sphere polar angle |
| $\|x\|$ | absolute value / modulus | a ket $\|x\rangle$ starts with it | |
| $^*$ | complex conjugate (physics) | convolution $f * g$ (🤖 CNNs) | |
| $T$ | transpose $A^T$ | the T gate (⚛️) | temperature in softmax |
| $\phi, \varphi$ | a phase angle | a feature map $\phi(x)$ (kernels) | |

## 9. Greek alphabet you'll actually use

| Letter | Name | Typical meaning |
|---|---|---|
| α β | alpha, beta | qubit amplitudes; Adam optimiser constants |
| γ δ | gamma, delta | QAOA angles; small change / Kronecker delta |
| ε | epsilon | tiny number, error tolerance |
| η | eta | learning rate |
| θ φ | theta, phi | angles, parameters, phases |
| λ | lambda | eigenvalue; regularisation strength |
| μ σ | mu, sigma | mean, std dev / sigmoid / Pauli |
| π | pi | 3.14159… (180°) |
| ρ | rho | density matrix |
| ψ Ψ | psi | a quantum state |
| Φ | capital phi | Bell state $\|\Phi^+\rangle$; normal CDF in GELU |
| Ω ω | omega | frequency |
| Σ ∏ | capital sigma, pi | sum, product |
| ∇ ∂ | nabla, partial | gradient, partial derivative |

---
➡️ Next: [00.0b Linear algebra from zero](00_0b_linear_algebra_basics.md) · 🏠 [Chapter index](notes.md)
