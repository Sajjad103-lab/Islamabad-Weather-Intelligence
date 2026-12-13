"""TEST-ONLY synthetic data (planted Markov structure). Never used for project results."""
import numpy as np
import pandas as pd

CODES = {"Sunny": 0, "Cloudy": 3, "Rainy": 61}


def make_synthetic_weather(n_days=900, seed=0, start="2022-01-01"):
    rng = np.random.default_rng(seed)
    P = np.array([[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.4, 0.4]])
    names = ["Sunny", "Cloudy", "Rainy"]
    hum_mean, pres_mean = [35, 60, 85], [955, 950, 944]
    s, rows = 0, []
    for d in pd.date_range(start, periods=n_days, freq="D"):
        s = rng.choice(3, p=P[s])
        rows.append({"date": d, "weather_code": CODES[names[s]],
                     "humidity_mean": rng.normal(hum_mean[s], 8), "pressure_mean": rng.normal(pres_mean[s], 3)})
    return pd.DataFrame(rows)
