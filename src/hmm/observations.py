"""Discretise humidity and pressure into 3 + 3 levels -> 9 observation symbols.

Thresholds are the 1/3 and 2/3 quantiles of the TRAINING data (fit), so no test
information leaks in. Symbol index = humidity_level * 3 + pressure_level.
Missing humidity or pressure -> symbol -1 (MISSING); the HMM treats it as uninformative.
"""
import numpy as np
import pandas as pd

HUMIDITY_LEVELS = ["Low", "Medium", "High"]
PRESSURE_LEVELS = ["Low", "Normal", "High"]
N_SYMBOLS = 9
MISSING = -1


def observation_names():
    return [f"{h} humidity + {p} pressure" for h in HUMIDITY_LEVELS for p in PRESSURE_LEVELS]


def _levels(values, thresholds):
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, MISSING, dtype=int)
    ok = ~np.isnan(values)
    out[ok] = np.digitize(values[ok], thresholds)  # <t1 ->0, [t1,t2) ->1, >=t2 ->2
    return out


class ObservationDiscretizer:
    def __init__(self, humidity_thresholds=None, pressure_thresholds=None):
        self.humidity_thresholds = humidity_thresholds
        self.pressure_thresholds = pressure_thresholds

    def fit(self, humidity, pressure, quantiles=(1 / 3, 2 / 3)):
        """Learn thresholds from training data only."""
        h = pd.Series(humidity).dropna()
        p = pd.Series(pressure).dropna()
        if len(h) < 3 or len(p) < 3:
            raise ValueError("Not enough non-missing training observations to set thresholds")
        self.humidity_thresholds = [float(x) for x in np.quantile(h, quantiles)]
        self.pressure_thresholds = [float(x) for x in np.quantile(p, quantiles)]
        return self

    def transform(self, humidity, pressure):
        if self.humidity_thresholds is None or self.pressure_thresholds is None:
            raise RuntimeError("Discretizer is not fitted")
        h = _levels(humidity, self.humidity_thresholds)
        p = _levels(pressure, self.pressure_thresholds)
        symbols = h * 3 + p
        symbols[(h == MISSING) | (p == MISSING)] = MISSING
        return symbols

    def transform_one(self, humidity, pressure):
        return int(self.transform([humidity], [pressure])[0])

    @staticmethod
    def symbol_name(symbol):
        return "Missing" if symbol == MISSING else observation_names()[int(symbol)]
