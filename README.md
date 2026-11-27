# quantum-ai-ml-e2e

My end-to-end journey learning **quantum computing for AI/ML**, from scratch to advanced.

📘 Full roadmap: [CURRICULUM.md](CURRICULUM.md)

## Progress

| # | Chapter | Status | Infographic |
|---|---|---|---|
| 00 | [Prerequisites — Math & Python Toolkit](chapters/00-prerequisites-math-python-toolkit/) | 🟨 | [view](chapters/00-prerequisites-math-python-toolkit/infographic.html) |
| 01 | [Why Quantum? From Classical Bits to Quantum Information](chapters/01-why-quantum-from-classical-bits/) | ⬜ | — |
| 02 | [Qubits & Quantum States](chapters/02-qubits-quantum-states/) | ⬜ | — |
| 03 | [Quantum Gates & Circuits](chapters/03-quantum-gates-circuits/) | ⬜ | — |
| 04 | [Multi-Qubit Systems & Entanglement](chapters/04-multiqubit-systems-entanglement/) | ⬜ | — |
| 05 | [Core Quantum Algorithms](chapters/05-core-quantum-algorithms/) | ⬜ | — |
| 06 | [Quantum Programming Frameworks & Hardware](chapters/06-quantum-programming-frameworks-hardware/) | ⬜ | — |
| 07 | [Noise, NISQ & Error Handling](chapters/07-noise-nisq-error-handling/) | ⬜ | — |
| 08 | [Variational Quantum Algorithms (VQA)](chapters/08-variational-quantum-algorithms-vqa/) | ⬜ | — |
| 09 | [Encoding Classical Data into Quantum States](chapters/09-encoding-classical-data-into-quantum/) | ⬜ | — |
| 10 | [Quantum Machine Learning — Core Models](chapters/10-quantum-machine-learning-core-models/) | ⬜ | — |
| 11 | [Advanced QML — Generative, RL & Theory](chapters/11-advanced-qml-generative-rl-theory/) | ⬜ | — |
| 12 | [Quantum-Inspired AI & Quantum for LLMs](chapters/12-quantuminspired-ai-quantum-for-llms/) | ⬜ | — |
| 13 | [End-to-End QML Engineering & Deployment](chapters/13-endtoend-qml-engineering-deployment/) | ⬜ | — |
| 14 | [Capstone & Research Frontier](chapters/14-capstone-research-frontier/) | ⬜ | — |

Status legend: ⬜ not started · 🟨 in progress · ✅ done

## Repo layout
```
quantum-ai-ml-e2e/
├── README.md            # progress tracker
├── CURRICULUM.md        # full chapter + sub-chapter guide
├── CLAUDE.md            # instructions for Claude (workflow, infographic rules)
├── requirements.txt
└── chapters/
    └── NN-chapter-name/
        ├── README.md          # sub-chapter checklist
        ├── notes.md           # learning notes
        ├── infographic.html   # add per chapter
        ├── code/
        └── assets/
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
