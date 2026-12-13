"""Central configuration: paths, coordinates, states and seasons."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "islamabad_weather.csv"
# WEATHER_PROCESSED_PATH lets tests/dashboard checks point at another file; normally unset.
PROCESSED_DATA_PATH = Path(os.environ.get("WEATHER_PROCESSED_PATH",
                                          PROJECT_ROOT / "data" / "processed" / "cleaned_weather.csv"))
# WEATHER_OUTPUT_DIR redirects outputs (used only for tests/dry runs); normally unset.
_OUT = Path(os.environ.get("WEATHER_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
RESULTS_DIR = _OUT / "results"
FIGURES_DIR = _OUT / "figures"

# Islamabad, Pakistan
LATITUDE = 33.6844
LONGITUDE = 73.0479
TIMEZONE = "Asia/Karachi"

# Default download window (at least three years are required by the assignment).
DEFAULT_START_DATE = "2022-01-01"

STATES = ["Sunny", "Cloudy", "Rainy"]

# Seasons used in the seasonal analysis (calendar months).
SEASONS = {"Monsoon": [6, 7, 8, 9], "Winter": [12, 1, 2]}

TRAIN_RATIO = 0.8
HMM_SMOOTHING = 1.0      # additive (Laplace) smoothing for HMM estimation
MARKOV_SMOOTHING = 0.0   # raw maximum-likelihood estimate by default


def processed_path():
    """Path of the processed dataset (re-reads WEATHER_PROCESSED_PATH on every call)."""
    return Path(os.environ.get("WEATHER_PROCESSED_PATH", PROCESSED_DATA_PATH))
