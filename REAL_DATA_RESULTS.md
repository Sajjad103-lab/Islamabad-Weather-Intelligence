# Real data results

Generated automatically on 2026-12-13 by `python -m src.pipeline summary` from the processed dataset. Nothing in this file is typed by hand.

## 1-3. Data provider, retrieval and coverage

- Provider: Open-Meteo Historical Weather API (archive-api.open-meteo.com; reanalysis-based, e.g. ERA5)
- Retrieved (UTC): 2026-12-13 11:16:01
- Location: lat 33.6844, lon 73.0479, timezone Asia/Karachi
- Dataset coverage: 2022-01-01 to 2026-12-06

## 4-5. Records and missing values

- Valid daily records after cleaning: 1801; days with a valid weather state: 1801

- Duplicate dates dropped: 0; invalid dates dropped: 0; missing calendar days: 0; excluded weather codes: 0


| Column | Missing values |
|---|---|
| date | 0 |
| weather_code | 0 |
| temp_mean | 0 |
| temp_max | 0 |
| temp_min | 0 |
| precipitation | 0 |
| wind_speed_max | 0 |
| humidity_mean | 0 |
| pressure_mean | 0 |
| humidity_hours | 0 |
| pressure_hours | 0 |
| weather_state | 0 |


## 6. Weather-state distribution

| State | Days | Share |
|---|---|---|
| Sunny | 478 | 26.5% |
| Cloudy | 554 | 30.8% |
| Rainy | 769 | 42.7% |


## 7. Markov transition matrix (training period 2022-01-01 to 2025-12-10)

| | Sunny | Cloudy | Rainy |
|---|---|---|---|
| Sunny | 58.2% | 27.9% | 13.9% |
| Cloudy | 19.8% | 53.1% | 27.1% |
| Rainy | 14.3% | 15.1% | 70.6% |

Counts:

| | Sunny | Cloudy | Rainy |
|---|---|---|---|
| Sunny | 238 | 114 | 57 |
| Cloudy | 86 | 231 | 118 |
| Rainy | 85 | 90 | 420 |


## 8. Steady-state distribution

Sunny: 28.4%, Cloudy: 30.2%, Rainy: 41.3% (converged: True, iterations: 31)


## 9. Monsoon matrix (610 days, 605 transitions)

| | Sunny | Cloudy | Rainy |
|---|---|---|---|
| Sunny | 49.6% | 14.7% | 35.7% |
| Cloudy | 23.2% | 37.7% | 39.1% |
| Rainy | 12.8% | 5.9% | 81.3% |


## 9. Winter matrix (426 days, 420 transitions)

| | Sunny | Cloudy | Rainy |
|---|---|---|---|
| Sunny | 53.3% | 40.2% | 6.5% |
| Cloudy | 15.8% | 61.6% | 22.7% |
| Rainy | 17.3% | 30.0% | 52.7% |


## 10-11. Evaluation on the chronological test set

Training: 2022-01-01 to 2025-12-10 (1440 days). Testing: 2025-12-11 to 2026-12-06 (361 days). All next-day models are scored on exactly the same test days.

| Model | Task | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Samples |
|---|---|---|---|---|---|---|
| Same-as-today baseline | Next-day forecast | 0.617 | 0.593 | 0.592 | 0.592 | 360 |
| Majority-class reference | Next-day forecast | 0.483 | 0.161 | 0.333 | 0.217 | 360 |
| Markov Chain | Next-day forecast | 0.617 | 0.593 | 0.592 | 0.592 | 360 |
| HMM (next-day) | Next-day forecast | 0.483 | 0.411 | 0.416 | 0.411 | 360 |
| HMM state inference (Viterbi) | State inference | 0.535 | 0.486 | 0.481 | 0.480 | 361 |
| HMM state inference (filtering) | State inference | 0.515 | 0.465 | 0.461 | 0.459 | 361 |


### Key findings (computed from the numbers above)

- On the same 360 next-day test cases, the Markov chain reached 61.7% accuracy and the same-as-today baseline 61.7% (+0.0 percentage points); macro F1 was 0.592 versus 0.592. Among the days where exactly one of the two was correct, the Markov chain was right on 0 and the baseline on 0; an exact McNemar test gives p = 1.000, so the difference is not statistically significant at the 5% level.
- The Markov chain predicts the single most likely next state, so it predicts Sunny on 68 days, Cloudy on 118 days, Rainy on 174 days.
- The HMM next-day forecast (posterior of today's hidden state times A) scored 48.3% accuracy and macro F1 0.411 on the same days; against the baseline it was right alone on 49 days and wrong alone on 97 days (McNemar p = 0.000, statistically significant at the 5% level). The majority-class reference, which always predicts Rainy, scored 48.3%.
- For same-day state inference from humidity and pressure, Viterbi decoding reached 53.5% accuracy (macro F1 0.480) and forward filtering 51.5%, against 48.2% for always labelling a day Rainy. This task labels the same day with that day's observations, so it is easier than forecasting tomorrow and its accuracy must not be compared directly with the next-day figures.
- For Markov Chain, the class with the lowest recall was Sunny (0.54, support 69).
- For HMM state inference (Viterbi), the class with the lowest recall was Sunny (0.23, support 69).
- Seasonally, the chance that a Rainy day is followed by another Rainy day was 81.3% in the Monsoon matrix (605 transitions) and 52.7% in the Winter matrix (420 transitions); Rainy days made up 66.7% of Monsoon days and 26.1% of Winter days. Entries estimated from few transitions are uncertain.


## 12. Generated figures

- `outputs\figures\accuracy_comparison.png`
- `outputs\figures\confusion_hmm__next_day.png`
- `outputs\figures\confusion_hmm_state_inference__filtering.png`
- `outputs\figures\confusion_hmm_state_inference__viterbi.png`
- `outputs\figures\confusion_majority_class_reference.png`
- `outputs\figures\confusion_markov_chain.png`
- `outputs\figures\confusion_same_as_today_baseline.png`
- `outputs\figures\forward_posterior.png`
- `outputs\figures\historical_humidity.png`
- `outputs\figures\historical_precipitation.png`
- `outputs\figures\historical_pressure.png`
- `outputs\figures\historical_temperature.png`
- `outputs\figures\hmm_emission.png`
- `outputs\figures\hmm_transition.png`
- `outputs\figures\humidity_pressure.png`
- `outputs\figures\markov_counts.png`
- `outputs\figures\markov_probabilities.png`
- `outputs\figures\markov_state_diagram.png`
- `outputs\figures\per_class_performance.png`
- `outputs\figures\prediction_n_day.png`
- `outputs\figures\prediction_next_day.png`
- `outputs\figures\seasonal_comparison.png`
- `outputs\figures\seasonal_monsoon_diagram.png`
- `outputs\figures\seasonal_monsoon_matrix.png`
- `outputs\figures\seasonal_winter_diagram.png`
- `outputs\figures\seasonal_winter_matrix.png`
- `outputs\figures\state_distribution.png`
- `outputs\figures\steady_state.png`
- `outputs\figures\viterbi_decoding.png`


## 13. Limitations

- Open-Meteo historical data is reanalysis-based, not official station data.
- Few years of data; seasonal matrices rest on limited transitions.
- First-order Markov model with three coarse states.
- Outputs are probabilistic estimates, not official forecasts.
