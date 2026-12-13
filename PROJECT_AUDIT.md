# Project audit (G-05, Islamabad Weather Prediction using Markov Models)

Status legend: **Done** = implemented and verified by tests/dry run; **Needs real run** = code complete but results require
your real downloaded data; **Group input** = must be completed by the team.

| # | Requirement | Where | Status |
|---|---|---|---|
| A | Real data via Open-Meteo, hourly->daily aggregation, raw/processed split, validation, CSV import fallback | `src/data_collection.py`, `src/preprocessing.py` | Done (parsing, validation, failure handling tested). **Needs real run**: the download was blocked in the development sandbox |
| B | Sunny/Cloudy/Rainy classification, documented policy | `src/weather_states.py` | Done (every category tested) |
| C | Markov chain: counts, P, next-day, N-day, steady state, heatmap, state diagram | `src/markov/*`, `src/visualization.py`, dashboard | Done (hand-computed tests; interactive Plotly + static diagrams) |
| D | HMM: pi, A, B, smoothing, Forward, Viterbi, decoding, next-day from posterior | `src/hmm/*` | Done (hand-computed and brute-force tests, 5000-step underflow test) |
| E | Seasonal Monsoon vs Winter, no cross-boundary transitions | `src/seasonal_analysis.py` | Done (boundary tests). **Needs real run** for real matrices |
| F | Chronological evaluation, baseline, accuracy/precision/recall/F1, confusion matrices, charts | `src/evaluation.py`, `src/figures.py` | Done. **Needs real run** for real metrics |
| G | Streamlit dashboard, 8 pages, real algorithms only | `dashboard/` | Done (all pages run in Streamlit AppTest on test-only data; first-run guard when data missing) |
| H | Modular architecture, imports from project root | whole repo | Done |
| I | Automated tests | `tests/` | Done - see FINAL_IMPLEMENTATION_REPORT.md |
| J1 | README | `README.md` | Done |
| J2 | Audit | this file | Done |
| R | Real-data run (download, experiments, 29 figures, discussion/conclusion text, REAL_DATA_RESULTS.md) | `src/pipeline.py`, `src/findings.py`, `src/results_summary.py` | **Blocked here** (no network). Fully automated: `.\run_all.ps1` |
| J3 | IEEE LaTeX report | `docs/report/main.tex`, `references.bib`, `generated/` | Written; tables/figures fill from real results. **Group input**: names, discussion of results, conclusion, AI-use wording. Not compiled with the official IEEEtran class here |
| J4 | Diagrams | `docs/diagrams/` (+ `outputs/figures` state diagrams after real run) | Done (structural). State diagrams with real probabilities need real run |
| J5 | Slides | `scripts/build_presentation.py` -> `docs/presentation/project_presentation.pptx` (29 slides) | Generator done; the .pptx in the ZIP has PENDING markers until `python -m src.pipeline all` runs on real data |
| - | hmmlearn bonus comparison | - | Not implemented (optional) |
| - | Baum-Welch (unsupervised) training | - | Not implemented; parameters are estimated from labelled training data |
| - | Git commits from all four members | `GIT_WORKFLOW.md` | **Group input** |
