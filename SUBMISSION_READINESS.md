# Submission readiness (G-05)

| Item | State | What is needed |
|---|---|---|
| Source code (data, Markov, HMM, Forward, Viterbi, evaluation, seasonal) | Ready, tested (see pytest result in FINAL_IMPLEMENTATION_REPORT.md) | - |
| Streamlit dashboard | Ready; shows setup help until data exists | Run once on real data and click through all pages |
| **Real Islamabad data** | **NOT DONE** (no network in the build environment) | `.\run_all.ps1` on your PC (or `import --csv`) |
| Real experiment results, 29 figures | Generated automatically by `python -m src.pipeline all` | Run it |
| REAL_DATA_RESULTS.md | Placeholder now; auto-written by the pipeline | Run it |
| IEEE report (`docs/report/main.tex`) | Complete text and equations; tables, figures, discussion and conclusion fill from real results | Run pipeline, compile with the official IEEEtran template, check 8-15 pages, fix any overfull boxes |
| Report human fields | Placeholders | Member names/emails, member contributions, any extra interpretation, university's AI-use declaration wording, verify `references.bib` |
| Slides (29) | Generator ready; deck currently shows PENDING | Run pipeline (`presentation` stage) and add member names to slide 1 |
| Git repository, commits from all four members | Not started | Follow `GIT_WORKFLOW.md`; real commits only |
| ZIP of final source | Make after the real run | PowerShell: `Compress-Archive` (exclude `.venv`) |
| Viva preparation | Code is commented and modular | Each member should be able to explain every module; read the Methodology sections of the report |

Checklist before submitting: `python -m pytest -q` passes; `REAL_DATA_RESULTS.md` says "Generated automatically"; no `PENDING` in the compiled PDF;
all `TODO` fields filled.
