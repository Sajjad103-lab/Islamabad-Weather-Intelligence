"""Cleaning of the raw dataset and helpers for working with calendar sequences."""
import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH, processed_path
from src.weather_states import classify_series

NUMERIC_COLUMNS = ["weather_code", "temp_mean", "temp_max", "temp_min", "precipitation",
                   "wind_speed_max", "humidity_mean", "pressure_mean"]
HUMIDITY_RANGE = (0.0, 100.0)    # percent
PRESSURE_RANGE = (700.0, 1100.0)  # hPa, surface pressure (Islamabad is ~500 m high, ~950 hPa)


def load_raw(path=RAW_DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data_collection download` "
            "or `python -m src.data_collection import --csv <file>` first.")
    return pd.read_csv(path)


def clean_weather_data(raw):
    """Return (clean DataFrame with weather_state, report dict)."""
    df = raw.copy()
    report = {"raw_rows": int(len(df))}
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    report["invalid_dates_dropped"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    report["duplicate_dates_dropped"] = int(df["date"].duplicated().sum())
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date").reset_index(drop=True)

    # Physically impossible readings become missing (never replaced by invented values).
    bad_h = ~df["humidity_mean"].between(*HUMIDITY_RANGE) & df["humidity_mean"].notna()
    bad_p = ~df["pressure_mean"].between(*PRESSURE_RANGE) & df["pressure_mean"].notna()
    df.loc[bad_h, "humidity_mean"] = float("nan")
    df.loc[bad_p, "pressure_mean"] = float("nan")
    report["out_of_range_humidity"] = int(bad_h.sum())
    report["out_of_range_pressure"] = int(bad_p.sum())

    df["weather_state"], state_report = classify_series(df["weather_code"])
    report["state_classification"] = state_report
    full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    report["missing_calendar_days"] = int(len(full_range) - len(df))
    report["missing_values"] = {c: int(df[c].isna().sum()) for c in df.columns}
    report["clean_rows"] = int(len(df))
    return df, report


def save_processed(df, path=PROCESSED_DATA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_processed(path=None):
    path = path or processed_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.pipeline preprocess` first.")
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def calendar_state_sequence(df, state_col="weather_state"):
    """Full daily calendar list of states; missing/absent days are None.

    Because absent days become None, no transition is ever counted across a data gap.
    """
    series = df.set_index("date")[state_col]
    full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
    return [None if pd.isna(v) else v for v in full.tolist()]


def chronological_split(df, train_ratio=0.8):
    """Earlier rows -> train, later rows -> test (no shuffling)."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    df = df.sort_values("date").reset_index(drop=True)
    cut = int(len(df) * train_ratio)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
