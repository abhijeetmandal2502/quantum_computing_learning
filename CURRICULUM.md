# ⚛️ Quantum Computing for AI/ML — Scratch to Advanced (E2E)

A chapter-by-chapter roadmap. Each chapter has its own folder in `chapters/` where you add an **HTML infographic** and a **learning-notes markdown** file.

**Total estimated time:** ~20–24 weeks at 8–10 hrs/week.

## Learning path

```
Foundations         Core QC              Quantum ML               Production & Frontier
00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12 → 13 → 14
🟢 Beginner ───────▶ 🟡 Intermediate ─────────────▶ 🔴 Advanced
```

## Table of contents

| # | Chapter | Level | Time | Folder |
|---|---|---|---|---|
| 00 | [Prerequisites — Math & Python Toolkit](#chapter-00) | 🟢 Beginner | 1 week | [`chapters/00-prerequisites-math-python-toolkit`](chapters/00-prerequisites-math-python-toolkit/) |
| 01 | [Why Quantum? From Classical Bits to Quantum Information](#chapter-01) | 🟢 Beginner | 3 days | [`chapters/01-why-quantum-from-classical-bits`](chapters/01-why-quantum-from-classical-bits/) |
| 02 | [Qubits & Quantum States](#chapter-02) | 🟢 Beginner | 1 week | [`chapters/02-qubits-quantum-states`](chapters/02-qubits-quantum-states/) |
| 03 | [Quantum Gates & Circuits](#chapter-03) | 🟢 Beginner | 1 week | [`chapters/03-quantum-gates-circuits`](chapters/03-quantum-gates-circuits/) |
| 04 | [Multi-Qubit Systems & Entanglement](#chapter-04) | 🟡 Intermediate | 1 week | [`chapters/04-multiqubit-systems-entanglement`](chapters/04-multiqubit-systems-entanglement/) |
| 05 | [Core Quantum Algorithms](#chapter-05) | 🟡 Intermediate | 2 weeks | [`chapters/05-core-quantum-algorithms`](chapters/05-core-quantum-algorithms/) |
| 06 | [Quantum Programming Frameworks & Hardware](#chapter-06) | 🟡 Intermediate | 1 week | [`chapters/06-quantum-programming-frameworks-hardware`](chapters/06-quantum-programming-frameworks-hardware/) |
| 07 | [Noise, NISQ & Error Handling](#chapter-07) | 🟡 Intermediate | 1 week | [`chapters/07-noise-nisq-error-handling`](chapters/07-noise-nisq-error-handling/) |
| 08 | [Variational Quantum Algorithms (VQA)](#chapter-08) | 🟡 Intermediate | 2 weeks | [`chapters/08-variational-quantum-algorithms-vqa`](chapters/08-variational-quantum-algorithms-vqa/) |
| 09 | [Encoding Classical Data into Quantum States](#chapter-09) | 🟡 Intermediate | 1 week | [`chapters/09-encoding-classical-data-into-quantum`](chapters/09-encoding-classical-data-into-quantum/) |
| 10 | [Quantum Machine Learning — Core Models](#chapter-10) | 🔴 Advanced | 2 weeks | [`chapters/10-quantum-machine-learning-core-models`](chapters/10-quantum-machine-learning-core-models/) |
| 11 | [Advanced QML — Generative, RL & Theory](#chapter-11) | 🔴 Advanced | 2 weeks | [`chapters/11-advanced-qml-generative-rl-theory`](chapters/11-advanced-qml-generative-rl-theory/) |
| 12 | [Quantum-Inspired AI & Quantum for LLMs](#chapter-12) | 🔴 Advanced | 1 week | [`chapters/12-quantuminspired-ai-quantum-for-llms`](chapters/12-quantuminspired-ai-quantum-for-llms/) |
| 13 | [End-to-End QML Engineering & Deployment](#chapter-13) | 🔴 Advanced | 2 weeks | [`chapters/13-endtoend-qml-engineering-deployment`](chapters/13-endtoend-qml-engineering-deployment/) |
| 14 | [Capstone & Research Frontier](#chapter-14) | 🔴 Advanced | 2–3 weeks | [`chapters/14-capstone-research-frontier`](chapters/14-capstone-research-frontier/) |

---

<a id="chapter-00"></a>
## Chapter 00 — Prerequisites — Math & Python Toolkit

**Level:** 🟢 Beginner · **Time:** 1 week · **Folder:** `chapters/00-prerequisites-math-python-toolkit/`

🎯 **Goal:** Build the math and coding base every later chapter leans on.

- **00.0 Foundations** — Symbols cheat-sheet, linear algebra from zero (vectors, matrices, Ax, linear transformation rules), activation functions & where they're used, linear algebra of Transformers (attention, shapes)
- **00.1 Complex numbers** — Rectangular/polar form, conjugates, Euler's formula e^{iθ}, modulus & phase
- **00.2 Linear algebra I** — Vectors, inner/outer products, norms, orthonormal bases
- **00.3 Linear algebra II** — Matrices, eigenvalues/eigenvectors, unitary & Hermitian matrices
- **00.4 Tensor (Kronecker) products** — Why n qubits live in a 2^n-dimensional space
- **00.5 Probability refresher** — Distributions, expectation, sampling, Born-rule intuition
- **00.6 Python + NumPy for QC** — Simulate a state vector and apply a matrix by hand

🛠️ **Hands-on:** Write a 30-line NumPy state-vector simulator for 1 qubit.

---

<a id="chapter-01"></a>
## Chapter 01 — Why Quantum? From Classical Bits to Quantum Information

**Level:** 🟢 Beginner · **Time:** 3 days · **Folder:** `chapters/01-why-quantum-from-classical-bits/`

🎯 **Goal:** Understand what makes quantum computing different, and where it actually helps.

- **01.1 Classical computing limits** — Bits, logic gates, complexity classes P / NP / BQP
- **01.2 Quantum mechanics in 4 postulates** — State, evolution, measurement, composite systems
- **01.3 Superposition, interference, entanglement** — The three resources quantum algorithms exploit
- **01.4 Hype vs reality** — NISQ era, fault tolerance, where quantum advantage is (and isn't) proven
- **01.5 Quantum + AI landscape** — QML, quantum-inspired ML, AI for quantum — the map of the field

🛠️ **Hands-on:** One-page explainer: 'Quantum advantage — what's real in 2026'.

---

<a id="chapter-02"></a>
## Chapter 02 — Qubits & Quantum States

**Level:** 🟢 Beginner · **Time:** 1 week · **Folder:** `chapters/02-qubits-quantum-states/`

🎯 **Goal:** Represent, visualize and measure a single qubit.

- **02.1 Dirac (bra-ket) notation** — |0⟩, |1⟩, ⟨ψ|, inner products
- **02.2 The qubit state vector** — α|0⟩ + β|1⟩, normalization, global vs relative phase
- **02.3 Bloch sphere** — Mapping θ, φ to a point; geometric intuition for gates
- **02.4 Measurement** — Born rule, computational vs other bases, collapse, shots
- **02.5 Density matrices** — Pure vs mixed states, trace, why noise needs ρ

🛠️ **Hands-on:** Interactive Bloch-sphere visualizer in your HTML infographic.

---

<a id="chapter-03"></a>
## Chapter 03 — Quantum Gates & Circuits

**Level:** 🟢 Beginner · **Time:** 1 week · **Folder:** `chapters/03-quantum-gates-circuits/`

🎯 **Goal:** Manipulate qubits with gates and read circuit diagrams fluently.

- **03.1 Single-qubit gates** — X, Y, Z, H, S, T and their matrices
- **03.2 Rotation gates** — Rx, Ry, Rz — the building blocks of trainable circuits
- **03.3 Multi-qubit gates** — CNOT, CZ, SWAP, Toffoli, controlled-U
- **03.4 Circuit model** — Reading/writing diagrams, depth, width, gate count
- **03.5 Universal gate sets** — Why {H, T, CNOT} is enough; Solovay–Kitaev idea
- **03.6 Compilation & transpilation** — Native gates, qubit connectivity, routing

🛠️ **Hands-on:** Build and simulate a 3-qubit circuit by hand and in Qiskit; compare.

---

<a id="chapter-04"></a>
## Chapter 04 — Multi-Qubit Systems & Entanglement

**Level:** 🟡 Intermediate · **Time:** 1 week · **Folder:** `chapters/04-multiqubit-systems-entanglement/`

🎯 **Goal:** Work with composite systems and the resource that powers quantum protocols.

- **04.1 Composite states** — Tensor products, separable vs entangled states
- **04.2 Bell states & GHZ states** — Creating and verifying entanglement
- **04.3 No-cloning theorem** — Why quantum data can't be copied — and why it matters for QML
- **04.4 Quantum teleportation** — Full protocol, step by step
- **04.5 Superdense coding** — 2 classical bits via 1 qubit
- **04.6 Measuring entanglement** — Partial trace, reduced density matrix, entanglement entropy

🛠️ **Hands-on:** Simulate teleportation and verify fidelity on a simulator.

---

<a id="chapter-05"></a>
## Chapter 05 — Core Quantum Algorithms

**Level:** 🟡 Intermediate · **Time:** 2 weeks · **Folder:** `chapters/05-core-quantum-algorithms/`

🎯 **Goal:** Learn the canonical algorithms and the tricks they share.

- **05.1 Deutsch–Jozsa & Bernstein–Vazirani** — Oracles and phase kickback
- **05.2 Grover's search** — Amplitude amplification, √N speedup, optimal iterations
- **05.3 Quantum Fourier Transform (QFT)** — Circuit construction and complexity
- **05.4 Quantum Phase Estimation (QPE)** — The subroutine behind many speedups
- **05.5 Shor's algorithm** — Period finding, factoring, impact on cryptography
- **05.6 HHL & linear systems** — Promise for ML — and the input/output caveats

🛠️ **Hands-on:** Implement Grover on 3–4 qubits; plot success probability vs iterations.

---

<a id="chapter-06"></a>
## Chapter 06 — Quantum Programming Frameworks & Hardware

**Level:** 🟡 Intermediate · **Time:** 1 week · **Folder:** `chapters/06-quantum-programming-frameworks-hardware/`

🎯 **Goal:** Get productive with the main SDKs and run on real devices.

- **06.1 Qiskit** — Circuits, primitives (Sampler/Estimator), transpiler, IBM Quantum
- **06.2 PennyLane** — Differentiable programming, devices, PyTorch/JAX interfaces
- **06.3 Cirq & TensorFlow Quantum** — Google stack overview
- **06.4 Simulators** — State-vector, density-matrix, tensor-network, GPU (cuQuantum)
- **06.5 Hardware modalities** — Superconducting, trapped ion, neutral atom, photonic — trade-offs
- **06.6 Cloud access** — IBM Quantum, Amazon Braket, Azure Quantum — jobs, queues, costs

🛠️ **Hands-on:** Run the same Bell circuit on a simulator and a real QPU; compare histograms.

---

<a id="chapter-07"></a>
## Chapter 07 — Noise, NISQ & Error Handling

**Level:** 🟡 Intermediate · **Time:** 1 week · **Folder:** `chapters/07-noise-nisq-error-handling/`

🎯 **Goal:** Understand why real devices are noisy and what to do about it.

- **07.1 Noise sources** — Decoherence (T1/T2), gate errors, readout errors, crosstalk
- **07.2 Noise models & channels** — Kraus operators, depolarizing, amplitude damping
- **07.3 Error mitigation** — ZNE, readout mitigation, probabilistic error cancellation
- **07.4 Quantum error correction basics** — Bit-flip/phase-flip codes, stabilizers
- **07.5 Surface codes & logical qubits** — Thresholds, overhead, road to fault tolerance

🛠️ **Hands-on:** Apply zero-noise extrapolation to a noisy circuit and measure improvement.

---

<a id="chapter-08"></a>
## Chapter 08 — Variational Quantum Algorithms (VQA)

**Level:** 🟡 Intermediate · **Time:** 2 weeks · **Folder:** `chapters/08-variational-quantum-algorithms-vqa/`

🎯 **Goal:** The hybrid quantum–classical loop that QML is built on.

- **08.1 Parameterized quantum circuits (PQC)** — Ansatz design, expressibility, entangling capability
- **08.2 Cost functions & observables** — Expectation values, Pauli decomposition
- **08.3 Quantum gradients** — Parameter-shift rule, finite differences, adjoint method
- **08.4 Optimizers** — Adam, SPSA, COBYLA, quantum natural gradient
- **08.5 VQE** — Ground-state energy of H₂ — the 'hello world' of VQA
- **08.6 QAOA** — MaxCut and combinatorial optimization
- **08.7 Barren plateaus** — Why training stalls and mitigation strategies

🛠️ **Hands-on:** VQE for H₂ in PennyLane; plot energy vs bond length.

---

<a id="chapter-09"></a>
## Chapter 09 — Encoding Classical Data into Quantum States

**Level:** 🟡 Intermediate · **Time:** 1 week · **Folder:** `chapters/09-encoding-classical-data-into-quantum/`

🎯 **Goal:** Data loading is the bottleneck of QML — learn the options and their costs.

- **09.1 Basis encoding** — Bits → computational basis states
- **09.2 Angle encoding** — Features → rotation angles
- **09.3 Amplitude encoding** — 2^n features in n qubits — and its state-prep cost
- **09.4 Feature maps & data re-uploading** — ZZFeatureMap, IQP, re-uploading for expressivity
- **09.5 Preprocessing for QML** — Scaling, PCA/dimensionality reduction, normalization

🛠️ **Hands-on:** Compare angle vs amplitude encoding on the Iris dataset.

---

<a id="chapter-10"></a>
## Chapter 10 — Quantum Machine Learning — Core Models

**Level:** 🔴 Advanced · **Time:** 2 weeks · **Folder:** `chapters/10-quantum-machine-learning-core-models/`

🎯 **Goal:** Build and train the main QML model families.

- **10.1 Quantum kernels & QSVM** — Kernel estimation, fidelity kernels, kernel alignment
- **10.2 Variational quantum classifiers (VQC)** — Architecture, loss, training loop
- **10.3 Quantum neural networks (QNN)** — Layers, measurement heads, regression vs classification
- **10.4 Hybrid classical–quantum models** — Quantum layers inside PyTorch / TensorFlow
- **10.5 Quantum CNNs (QCNN)** — Convolution + pooling on qubits
- **10.6 Benchmarking honestly** — Classical baselines, shot noise, generalization bounds

🛠️ **Hands-on:** Hybrid PyTorch + PennyLane classifier on a reduced MNIST (0 vs 1).

---

<a id="chapter-11"></a>
## Chapter 11 — Advanced QML — Generative, RL & Theory

**Level:** 🔴 Advanced · **Time:** 2 weeks · **Folder:** `chapters/11-advanced-qml-generative-rl-theory/`

🎯 **Goal:** Frontier models and the theory that tells you when QML can win.

- **11.1 Quantum generative models** — Quantum circuit Born machines, QGANs, quantum Boltzmann machines
- **11.2 Quantum reinforcement learning** — VQC policies, quantum-enhanced agents
- **11.3 Quantum transformers & attention** — Current proposals and their limits
- **11.4 Learning theory for QML** — Expressivity, trainability, generalization
- **11.5 Dequantization** — Tang-style classical algorithms that erase claimed speedups
- **11.6 Quantum data & quantum advantage in learning** — Learning from quantum experiments

🛠️ **Hands-on:** Train a Born machine to learn a bars-and-stripes distribution.

---

<a id="chapter-12"></a>
## Chapter 12 — Quantum-Inspired AI & Quantum for LLMs

**Level:** 🔴 Advanced · **Time:** 1 week · **Folder:** `chapters/12-quantuminspired-ai-quantum-for-llms/`

🎯 **Goal:** Where quantum ideas help today's AI on classical hardware.

- **12.1 Tensor networks** — MPS, PEPS, tree tensor networks — the bridge between QC and ML
- **12.2 Model compression with tensor networks** — Compressing LLM / CNN weights
- **12.3 Quantum-inspired optimization** — Simulated bifurcation, quantum annealing (D-Wave) for ML tasks
- **12.4 AI for quantum** — ML for error decoding, circuit optimization, calibration
- **12.5 Quantum + LLM agents** — LLM agents that generate/optimize circuits; quantum tools via MCP

🛠️ **Hands-on:** Compress a small MLP layer with an MPS and measure accuracy vs parameters.

---

<a id="chapter-13"></a>
## Chapter 13 — End-to-End QML Engineering & Deployment

**Level:** 🔴 Advanced · **Time:** 2 weeks · **Folder:** `chapters/13-endtoend-qml-engineering-deployment/`

🎯 **Goal:** Ship a QML pipeline like a production ML system.

- **13.1 Project structure** — Data → encoding → model → training → evaluation → serving
- **13.2 Experiment tracking** — MLflow / W&B for quantum runs, seeds, shots, backends
- **13.3 Running at scale** — Batching circuits, Qiskit Runtime sessions, GPU simulators
- **13.4 Serving a hybrid model** — FastAPI service calling a simulator or cloud QPU
- **13.5 Cost & latency management** — Queue times, shot budgets, caching, fallbacks to classical
- **13.6 CI/CD & testing** — Unit tests for circuits, regression tests on simulators, Docker

🛠️ **Hands-on:** FastAPI endpoint serving a hybrid classifier, Dockerized, with MLflow tracking.

---

<a id="chapter-14"></a>
## Chapter 14 — Capstone & Research Frontier

**Level:** 🔴 Advanced · **Time:** 2–3 weeks · **Folder:** `chapters/14-capstone-research-frontier/`

🎯 **Goal:** Pull everything together and learn to keep up with the field.

- **14.1 Reading QML papers** — How to read arXiv quant-ph / QML papers critically
- **14.2 Capstone options** — Quantum kernel fraud detection · QAOA portfolio optimization · QGAN data augmentation · Tensor-network LLM compression
- **14.3 Reproducing a paper** — Pick one recent QML paper and reproduce its key result
- **14.4 Fault-tolerant future** — Logical-qubit roadmaps and which ML algorithms they unlock
- **14.5 Portfolio & community** — Qiskit/PennyLane challenges, open-source contributions, blogging

🛠️ **Hands-on:** Capstone repo + write-up + HTML infographic summarizing results.

---

## Recommended resources

- **Books:** *Quantum Computation and Quantum Information* (Nielsen & Chuang); *Machine Learning with Quantum Computers* (Schuld & Petruccione); *Quantum Computing: An Applied Approach* (Hidary)
- **Courses:** IBM Quantum Learning (Qiskit); PennyLane Codebook & QML demos; Xanadu QML tutorials
- **Docs:** Qiskit · PennyLane · Cirq / TensorFlow Quantum · Amazon Braket · Azure Quantum · NVIDIA cuQuantum / CUDA-Q
- **Papers:** arXiv `quant-ph` + `cs.LG`; start with review papers on variational algorithms, quantum kernels and barren plateaus
