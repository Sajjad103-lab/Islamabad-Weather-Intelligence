# Islamabad Weather Intelligence
Weather prediction using Markov Chains and Hidden Markov Models - CS-344L Artificial Intelligence Lab, Group G-05, BSCS-V Fall 2026, Air University Islamabad.

> **Educational AI project.** Its outputs are probabilistic estimates based on historical weather patterns and must not be treated as official meteorological forecasts or used as the sole basis for safety-critical decisions.

## Features
- Real daily Islamabad weather from the Open-Meteo Historical Weather API (or your own CSV).
- Current Islamabad conditions from Open-Meteo Forecast API; live readings stay separate from historical training data.
- Sunny / Cloudy / Rainy classification with a documented WMO-code policy.
- Markov chain from scratch: counts, probability matrix, next-day and N-day prediction, steady state, heatmaps, state diagram.
- Hidden Markov Model from scratch: pi, A, B, scaled Forward algorithm, log-space Viterbi, posterior and next-state prediction.
- Chronological evaluation vs a same-as-today baseline (accuracy, macro precision/recall/F1, confusion matrices).
- Monsoon vs Winter seasonal matrices. 8-page Streamlit dashboard. 80 automated tests.
- IEEE LaTeX report, slide generator and diagrams that use your **real** results.

## Technologies
Python 3, NumPy, Pandas, Requests, scikit-learn (metrics only), Matplotlib, Seaborn, Plotly, NetworkX, Streamlit, Pytest, python-pptx, LaTeX.

## Setup (Windows PowerShell, Python 3.10+)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process Bypass`.

## 1. Collect data
```
python -m src.data_collection download
```
Downloads year by year (default start 2022-01-01, ending a week before today) to `data\raw\islamabad_weather.csv` and prints statistics.
Options: `--start 2021-01-01 --end 2025-12-31`.
**API unavailable?** Import your own CSV (required columns `date, weather_code, humidity_mean, pressure_mean`; optional `temp_mean, temp_max, temp_min, precipitation, wind_speed_max`):
```
python -m src.data_collection import --csv path\to\file.csv
```
No data is ever generated artificially.

## 2. Run the pipeline
```
python -m src.pipeline preprocess   # -> data\processed\cleaned_weather.csv, outputs\results\preprocessing_report.json
python -m src.pipeline evaluate     # -> outputs\results\model_comparison.csv, evaluation_summary.json
python -m src.pipeline seasonal     # prints the Monsoon/Winter comparison
python -m src.pipeline figures      # -> outputs\figures\*.png
python -m src.pipeline report       # -> docs\report\generated\*.tex (tables, macros, discussion, conclusion)
python -m src.pipeline summary      # -> REAL_DATA_RESULTS.md, outputs\results\key_findings.json
python -m src.pipeline presentation # -> docs\presentation\project_presentation.pptx (29 slides)
python -m src.pipeline all          # all of the above
```
Or do everything in one go (PowerShell): `.\run_all.ps1` (add `-SkipDownload` after importing a CSV).
```
```

## 3. Dashboard
```
streamlit run dashboard\app.py
```
Pages: Home, Historical Weather, Markov Chain, Hidden Markov Model, Weather Prediction, Seasonal Analysis, Model Evaluation, About.
Without processed data every page shows setup instructions.

## 4. Tests
```
python -m pytest -q
```

## 5. Report, diagrams, slides
```
python docs\diagrams\make_diagrams.py        # structural diagrams
python -m src.pipeline all                   # figures + LaTeX tables from real results
cd docs\report; latexmk -pdf main.tex        # needs a LaTeX install (e.g. MiKTeX) with IEEEtran
cd ..\..; python -m src.pipeline presentation   # docs\presentation\project_presentation.pptx
```
Search the report for `TODO` and `PENDING`: member names, discussion of real results, conclusion and the AI-use wording must be completed by the group.

## Project layout
`src/` algorithms (`markov/`, `hmm/`, `evaluation.py`, `seasonal_analysis.py`) · `dashboard/` Streamlit app · `tests/` · `data/raw`, `data/processed` · `outputs/` · `docs/` · `notebooks/` · `GIT_WORKFLOW.md` · `PROJECT_AUDIT.md` · `FINAL_IMPLEMENTATION_REPORT.md`

## Method summary
- **States:** Sunny (WMO 0-1), Cloudy (2, 3, 45, 48), Rainy (51-67, 80-82, 95-99). Snow (71-77, 85, 86) and unknown codes are excluded, never relabelled.
- **Live weather:** The prediction page requests current temperature, relative humidity, surface pressure, wind speed and WMO weather code in `Asia/Karachi`. The live WMO code uses the same `src.weather_states` classifier as historical records. If the API fails, the page labels the latest historical observation separately and never presents it as live.
- **Prediction dates:** Forecast dates always begin tomorrow in `Asia/Karachi`, regardless of the last available historical date. The Markov model starts from today's live classified state when available; the HMM uses its latest Forward-filtered posterior from current humidity/pressure and recent observations, falling back to complete historical measurements when needed.
- **Markov chain:** `P(i,j) = N(i,j)/N(i,.)`, `S1 = S0 P`, `Sn = S0 P^n`, steady state `pi P = pi` by iteration (lazy chain fallback for periodic matrices).
- **HMM:** hidden = weather state; observation = 3 humidity x 3 pressure levels (training-data terciles). Smoothed counting on the training split. Scaled Forward gives likelihood and filtered posterior; Viterbi (log space) gives the best state path. The Forward likelihood is *not* a forecast; the forecast is `posterior x A`.
- **Evaluation:** chronological 80/20 split; next-day forecast (baseline, majority class, Markov, HMM) and state inference (HMM Viterbi / filtering) are reported separately. Macro metrics use classes present in the test set.
- **Seasons:** Monsoon (Jun-Sep) and Winter (Dec-Feb); no transition is counted across season boundaries or data gaps.

## Limitations
Few years of data; first-order assumption; 3 coarse states; reanalysis data is not station data; seasonal matrices rest on limited transitions.

## Team contributions
| Member | Name | Work |
|---|---|---|
| 1 | _fill in_ | Data collection, preprocessing |
| 2 | _fill in_ | Markov chain |
| 3 | _fill in_ | HMM, Forward, Viterbi |
| 4 | _fill in_ | Dashboard, evaluation, seasonal, integration |

## References
Rabiner (1989) HMM tutorial, Proc. IEEE; Viterbi (1967); Gabriel & Neumann (1962); Hughes & Guttorp (1994); Open-Meteo (Zippenfenig). Full list in `docs/report/references.bib` - verify each entry before submission.
