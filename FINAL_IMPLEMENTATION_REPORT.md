# Final implementation report

## Update (real-data phase)
The network was retried and is still blocked (Open-Meteo, NASA POWER, Meteostat unreachable; the web-fetch tool only opens URLs from search results). No real data exists in the project; the real-data experiments could not be run. Added in this phase: provenance metadata at download, HMM next-day scored on exactly the baseline/Markov test days (enforced by a runtime check), 10 additional figure types (29 in total), `src/findings.py` (results-driven discussion/conclusion with an exact McNemar test), `src/results_summary.py` (REAL_DATA_RESULTS.md), pipeline stages `summary` and `presentation`, a 29-slide deck generator, a Forward/Viterbi chart on the HMM page and `run_all.ps1`. Dry-run verification used a temporary copy with test-only synthetic data (all stages incl. LaTeX and slides ran; zero PENDING boxes left in the compiled report); none of it is in the project.

## Honest status
The software is complete and tested. **The project has not yet been run on real Islamabad data**, because the development
sandbox could not reach Open-Meteo. Every number in the report, slides and dashboard is computed from your data at run time;
nothing is hard-coded. Experiments with test-only synthetic data were used solely to verify that code paths work and were
kept out of the project (`data/` and `outputs/` are empty).

## Features completed
Data collection + CSV import; cleaning and classification; Markov chain; HMM (Forward, Viterbi); evaluation vs baselines;
seasonal analysis; 8-page dashboard; figure, LaTeX-table, diagram and slide generators; notebook; Git guide.

## Algorithms implemented from scratch
Transition counting, row normalisation with smoothing and empty-row policy; `S0 P^n`; iterative stationary distribution
(with lazy-chain fallback for periodic chains); tercile discretisation; supervised HMM estimation; scaled Forward algorithm;
log-space Viterbi with backtracking; chronological evaluation; seasonal transition counting.

## Files
- Created (all under the project root): `src/` (config, data_collection, preprocessing, weather_states, evaluation, seasonal_analysis,
  visualization, figures, report_assets, pipeline, `markov/`, `hmm/`), `dashboard/` (app, 7 pages, components), `tests/` (11 test files + helpers),
  `docs/diagrams/make_diagrams.py` + 5 PNG, `docs/report/main.tex`, `references.bib`, `scripts/build_presentation.py`,
  `docs/presentation/project_presentation.pptx`, `notebooks/experiments.ipynb`, `README.md`, `PROJECT_AUDIT.md`, `GIT_WORKFLOW.md`,
  `requirements.txt`, `.gitignore`, `pytest.ini`.
- Modified during this session after first creation: `src/config.py` (output/data path overrides for dry runs), `src/preprocessing.py`,
  `src/pipeline.py` (figures/report stages), `dashboard/components/charts.py` and `2_Markov_Chain.py` (interactive diagram).

## Tests executed (actual result of the last run)
```
python -m pytest -q  ->  80 passed in 6.82s
```
They cover: API parsing, hourly aggregation, invalid payloads, connection failure, CSV import, cleaning, all weather-code categories,
transition counts, normalisation, empty rows, smoothing, next-day/N-day prediction, steady state (incl. periodic), discretisation,
HMM parameter estimation, Forward (hand value 0.1246 and brute force, underflow), Viterbi (hand value 0.084, brute force, backtracking),
metrics, baseline, leakage-free chronological pipeline, seasonal boundaries, figure and LaTeX generation, and a smoke run of every dashboard page.
Also run (not part of pytest): the pipeline stages, report compilation and slide rendering on a temporary copy with test-only data.

## Data collection status
`python -m src.data_collection download` was executed and failed with a clear name-resolution error (no network access to Open-Meteo
in the sandbox) - the error message and CSV fallback worked as designed. **Run it on your PC.**

## Remaining limitations
- Real-data experiments, and therefore real results, are pending.
- Report not compiled with the official `IEEEtran.cls` here (only with a stand-in class to check syntax); the 8-15 page length must be confirmed on your machine.
- Windows commands are untested on Windows (they mirror the Linux commands that were run).
- Interactive Plotly state diagram verified to run, not visually inspected.
- Citations in `references.bib` are from memory of standard works; verify each before submission.
- No hmmlearn comparison, no Baum-Welch training.
- Member names, commit history, results discussion, conclusion and university AI-use wording are for the group to complete.

## Exact Windows commands
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_collection download
python -m src.pipeline all
python -m pytest -q
streamlit run dashboard\app.py
python docs\diagrams\make_diagrams.py
python scripts\build_presentation.py
cd docs\report
latexmk -pdf main.tex
```
