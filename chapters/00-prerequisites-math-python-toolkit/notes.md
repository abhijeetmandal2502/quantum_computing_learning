# Notes — Chapter 00: Prerequisites — Math & Python Toolkit

> One file per sub-chapter. Each covers: idea → math → code → gotchas → practice (with answers).
> 🎨 Visual summary: [infographic.html](infographic.html) · 🐍 Runnable checks: [code/00_0_foundations.py](code/00_0_foundations.py) · [code/00_0d_transformer_attention.py](code/00_0d_transformer_attention.py) · [code/00_math_toolkit.py](code/00_math_toolkit.py)

| # | Topic | File | One-line takeaway | Time |
|---|---|---|---|---|
| 00.0a | Symbols cheat-sheet | [00_0a_symbols_cheatsheet.md](00_0a_symbols_cheatsheet.md) | Every symbol: how to read it, what it means, where it's used | reference |
| 00.0b | Linear algebra from zero | [00_0b_linear_algebra_basics.md](00_0b_linear_algebra_basics.md) | Scalars → vectors → matrices → linear transformation rules (§7b); layer $Wx+b$ and gate $U\|\psi\rangle$ are the same operation | 1–2 days |
| 00.0c | Activation functions | [00_0c_activation_functions.md](00_0c_activation_functions.md) | Why non-linearity matters, every common activation and where it's used; quantum neuron = $\cos(x+\theta)$ | 1 day |
| 00.0d | Linear algebra of Transformers | [00_0d_transformer_linear_algebra.md](00_0d_transformer_linear_algebra.md) | Attention $=\mathrm{softmax}(QK^T/\sqrt{d_k})V$; track every shape; ≈ $12d^2$ params per layer | 1 day |
| 00.1 | Complex numbers | [00_1_complex_numbers.md](00_1_complex_numbers.md) | Amplitude = size + phase; $\|z\|^2 = zz^*$ is the probability part | 1–2 days |
| 00.2 | Vectors & inner products (+ Dirac bridge) | [00_2_vectors_inner_products.md](00_2_vectors_inner_products.md) | A state is a unit complex vector; $\langle u\|v\rangle$ conjugates the first vector | 2 days |
| 00.3 | Matrices: unitary, Hermitian, eigen | [00_3_matrices_unitary_hermitian.md](00_3_matrices_unitary_hermitian.md) | Gates are unitary ($U^\dagger U=I$); observables are Hermitian; outcomes are eigenvalues | 2–3 days |
| 00.4 | Tensor products | [00_4_tensor_products.md](00_4_tensor_products.md) | n qubits → $2^n$ amplitudes; non-factorable states are entangled | 1 day |
| 00.5 | Probability & Born rule | [00_5_probability_born_rule.md](00_5_probability_born_rule.md) | $P(x)=\|c_x\|^2$; you only get shots, error ~ $1/\sqrt N$ | ½ day |
| 00.6 | Python + NumPy for QC | [code/00_math_toolkit.py](code/00_math_toolkit.py) | 1-qubit state-vector simulator + checks for every formula | — |

## Suggested order
00.0a (keep open) → 00.0b → 00.0c → 00.0d → 00.1 → 00.2 → start **02.1–02.2** (Dirac notation & the qubit) → 00.3 → 00.4 → 00.5 → run the code.

## How to use
1. Read the sub-chapter file, then play with the matching section of the infographic.
2. Do the practice questions before opening the answers.
3. Run `python code/00_math_toolkit.py` and change numbers to test yourself.
4. Tick the sub-chapter in [README.md](README.md) when done.

## My notes / questions
<!-- Add your own insights and open questions here as you study -->
- 
