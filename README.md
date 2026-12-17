# Islamabad Weather Intelligence

CS-344L Artificial Intelligence Lab · Group G-05

The project uses historical daily weather in Islamabad to model Sunny, Cloudy, and Rainy states. Predictions are probabilistic estimates and are not official weather forecasts.

## Run the dashboard

From the project directory, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

The bundled Open-Meteo historical data covers January 1, 2022 through December 10, 2026.

- **Home** shows live Open-Meteo conditions and one to seven days of Markov probabilities. When today's state is unavailable, it shows a dated prediction example from the last classified historical day.
- **Markov Chain** shows the transition matrix, state diagram, and steady-state distribution.
- **Hidden Markov Model** uses humidity and pressure levels as observations, with Forward and Viterbi implemented from scratch.
- **Seasonal Analysis** compares monsoon and winter transition matrices.
- **Model Evaluation** compares next-day accuracy against a same-as-today baseline with a chronological 80/20 split.

Drag to rotate the 3D Markov network, or switch to the static diagram. Transition motion starts only when you select **Play motion**. The seasonal view has date and season filters, and the evaluation view has a model selector for the confusion matrix.

## Refresh data, reproduce results, or run tests

```powershell
.\.venv\Scripts\python.exe -m src.data_collection download
.\.venv\Scripts\python.exe -m src.pipeline all
.\.venv\Scripts\python.exe -m pytest -q
```

For a local CSV, replace the download command with `python -m src.data_collection import --csv path/to/weather.csv`. The CSV needs `date`, `weather_code`, `humidity_mean`, and `pressure_mean`.

The pipeline writes results and figures to `outputs/`. The LaTeX report is in `docs/report/main.tex`.