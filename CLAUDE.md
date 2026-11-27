# CLAUDE.md — Quantum Computing for AI/ML (Learning Repo)

Instructions for Claude when working in this repo. This is Abhi's personal, end-to-end
self-study of quantum computing for AI/ML, from scratch to advanced.

## What this repo is
- `CURRICULUM.md` — the master roadmap: 15 chapters (00–14) with numbered sub-chapters (e.g. `08.5 VQE`).
  Treat it as the source of truth for chapter numbers, titles and order.
- `README.md` — progress tracker table (status + infographic link per chapter).
- `chapters/NN-<slug>/` — one folder per chapter:
  - `README.md` — sub-chapter checklist (`- [ ]` / `- [x]`) and status line
  - `notes.md` — learning notes, one `##` section per sub-chapter
  - `infographic.html` — single-file visual summary of the chapter
  - `code/` — notebooks and scripts (`.ipynb`, `.py`)
  - `assets/` — images, diagrams, exports

## Workflow: when Abhi learns a topic
When Abhi says he studied / wants to learn a chapter or sub-chapter:
1. **Find the folder** from `CURRICULUM.md` (match by number or title). Never invent new chapter numbers;
   if a topic doesn't fit, ask whether to add it as a sub-chapter or a new appendix chapter.
2. **Write / update `notes.md`** — fill the matching `## NN.x` section:
   key idea → math (LaTeX in `$...$`) → runnable code → gotchas/questions. Keep existing notes; append, don't overwrite.
3. **Create / update `infographic.html`** (rules below).
4. **Add code** to `code/` when there is a hands-on piece. Name files `NN_x_<topic>.py` / `.ipynb`.
5. **Update progress**:
   - tick the sub-chapter in the chapter `README.md` and set `**Status:**` to 🟨 In progress or ✅ Done
   - update the chapter row in root `README.md` (status emoji + `[view](chapters/NN-.../infographic.html)`)
6. **Commit** with a message like `ch08: VQE notes + infographic` (see Git below).
7. Summarise what was added in 2–3 lines.

## Infographic rules (`infographic.html`)
- One self-contained HTML file: inline CSS/JS, no build step. CDN only for KaTeX/MathJax or a chart lib if needed.
- Dark theme, readable on mobile, print-friendly.
- Structure: title + chapter number → "big idea" in one sentence → visual diagram(s)
  (SVG circuits, Bloch sphere, flow of the algorithm) → key formulas → sub-chapter cards →
  "common mistakes" → "next chapter" link.
- Prefer SVG over images. Interactive elements (sliders for θ/φ, step-through circuits) are welcome but optional.
- Footer: chapter number, date last updated, link back to `../../README.md`.

## Notes style
- Explain from first principles, then the intuition, then the math, then code.
- Abhi is an experienced engineer (Python, FastAPI, RAG/agentic AI, cloud) — skip generic programming basics,
  go deep on quantum concepts and the math.
- Connect QML topics back to classical ML equivalents (kernels ↔ SVM, PQC ↔ neural net, etc.).
- Be honest about hype: note when a claimed quantum advantage is unproven or dequantized.

## Code conventions
- Python 3.11+, deps in `requirements.txt` (Qiskit, qiskit-aer, PennyLane, PyTorch, scikit-learn, MLflow, FastAPI).
- Default to simulators; mark any real-QPU code clearly and keep shot counts small (cost).
- Seed randomness; print/plot results so notebooks are reproducible.
- Never commit API tokens (IBM Quantum, AWS Braket, Azure Quantum) — use `.env` (gitignored).

## Git
- Branch: `main`. Small, focused commits, prefix with chapter: `ch05: grover notes`, `ch10: qsvm infographic`.
- Don't rewrite history or force-push.

## Do not
- Don't reorder or renumber chapters without asking.
- Don't delete existing notes or infographics; update in place.
- Don't create files outside the chapter folder structure unless asked.
