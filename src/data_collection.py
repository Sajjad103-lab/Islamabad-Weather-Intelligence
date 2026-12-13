"""Download Islamabad daily weather from the Open-Meteo Historical Weather API.

Daily variables come directly from the API; hourly relative humidity and surface
pressure are aggregated into daily means (the number of valid hours is kept so that
missing values stay visible). If the API is unreachable you can import your own CSV
with `python -m src.data_collection import --csv yourfile.csv`.
No data is ever generated or filled in artificially.
"""
import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone

from pathlib import Path

import pandas as pd
import requests

from src.config import (DEFAULT_START_DATE, LATITUDE, LONGITUDE, RAW_DATA_PATH, TIMEZONE)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARS = ["weather_code", "temperature_2m_mean", "temperature_2m_max",
              "temperature_2m_min", "precipitation_sum", "wind_speed_10m_max"]
HOURLY_VARS = ["relative_humidity_2m", "surface_pressure"]

RAW_COLUMNS = ["date", "weather_code", "temp_mean", "temp_max", "temp_min",
               "precipitation", "wind_speed_max", "humidity_mean", "pressure_mean",
               "humidity_hours", "pressure_hours"]
REQUIRED_CSV_COLUMNS = ["date", "weather_code", "humidity_mean", "pressure_mean"]


class DataCollectionError(Exception):
    """Raised when data cannot be downloaded, parsed or validated."""


def fetch_open_meteo(start_date, end_date, retries=3, timeout=60, session=None):
    """Request one date range from the API and return the decoded JSON payload."""
    params = {"latitude": LATITUDE, "longitude": LONGITUDE, "timezone": TIMEZONE,
              "start_date": start_date, "end_date": end_date,
              "daily": ",".join(DAILY_VARS), "hourly": ",".join(HOURLY_VARS)}
    getter = session.get if session else requests.get
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = getter(ARCHIVE_URL, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_error = f"connection problem: {exc}"
        else:
            try:
                payload = response.json()
            except ValueError:
                payload = None
            if response.status_code == 200 and isinstance(payload, dict):
                if payload.get("error"):
                    raise DataCollectionError(f"API error: {payload.get('reason')}")
                return payload
            reason = payload.get("reason") if isinstance(payload, dict) else "non-JSON response"
            last_error = f"HTTP {response.status_code}: {reason}"
        if attempt < retries:
            time.sleep(2 * attempt)
    raise DataCollectionError(
        f"Could not download {start_date}..{end_date} after {retries} attempts ({last_error}). "
        "Check your internet connection or import a CSV with "
        "`python -m src.data_collection import --csv <file>`.")


def parse_open_meteo_response(payload):
    """Convert one API payload into a tidy daily DataFrame (RAW_COLUMNS)."""
    for block, variables in (("daily", DAILY_VARS), ("hourly", HOURLY_VARS)):
        if block not in payload:
            raise DataCollectionError(f"Invalid API response: missing '{block}' block.")
        missing = [v for v in ["time"] + variables if v not in payload[block]]
        if missing:
            raise DataCollectionError(f"Invalid API response: missing {block} columns {missing}.")
        lengths = {len(payload[block][v]) for v in ["time"] + variables}
        if len(lengths) != 1:
            raise DataCollectionError(f"Invalid API response: '{block}' columns differ in length.")

    daily = pd.DataFrame(payload["daily"])
    daily["date"] = pd.to_datetime(daily["time"])
    daily = daily.rename(columns={
        "temperature_2m_mean": "temp_mean", "temperature_2m_max": "temp_max",
        "temperature_2m_min": "temp_min", "precipitation_sum": "precipitation",
        "wind_speed_10m_max": "wind_speed_max"})

    hourly = pd.DataFrame(payload["hourly"])
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()
    grouped = hourly.groupby("date")
    agg = pd.DataFrame({
        "humidity_mean": grouped["relative_humidity_2m"].mean(),   # NaN ignored; all-NaN -> NaN
        "pressure_mean": grouped["surface_pressure"].mean(),
        "humidity_hours": grouped["relative_humidity_2m"].count(),  # how many valid hours
        "pressure_hours": grouped["surface_pressure"].count(),
    }).reset_index()
    merged = daily.merge(agg, on="date", how="left")
    return merged[RAW_COLUMNS]


def download_history(start_date=DEFAULT_START_DATE, end_date=None):
    """Download [start_date, end_date] year by year and return one raw DataFrame."""
    # The archive lags a few days behind today, so stop a week before today.
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp(date.today() - timedelta(days=7))
    start = pd.Timestamp(start_date)
    if start >= end:
        raise DataCollectionError("start_date must be earlier than end_date.")
    frames, cursor = [], start
    while cursor <= end:
        chunk_end = min(pd.Timestamp(year=cursor.year, month=12, day=31), end)
        print(f"Downloading {cursor.date()} -> {chunk_end.date()} ...")
        payload = fetch_open_meteo(cursor.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d"))
        frames.append(parse_open_meteo_response(payload))
        cursor = chunk_end + pd.Timedelta(days=1)
    return pd.concat(frames, ignore_index=True)


def import_csv(csv_path):
    """Load a user-provided CSV. Optional columns that are absent are left as NaN."""
    try:
        df = pd.read_csv(csv_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataCollectionError(f"Cannot read CSV '{csv_path}': {exc}") from exc
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise DataCollectionError(f"CSV is missing required columns: {missing}")
    for col in RAW_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
    return df[RAW_COLUMNS]


def collection_stats(df):
    """Simple statistics shown after collection."""
    dates = pd.to_datetime(df["date"], errors="coerce")
    return {
        "rows": int(len(df)),
        "first_date": str(dates.min().date()) if dates.notna().any() else None,
        "last_date": str(dates.max().date()) if dates.notna().any() else None,
        "duplicate_dates": int(dates.duplicated().sum()),
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns},
    }


def write_metadata(df, source, path=RAW_DATA_PATH, **extra):
    """Record where the data came from (source, retrieval time, location, coverage)."""
    stats = collection_stats(df)
    meta = {"source": source, "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": TIMEZONE,
            "first_date": stats["first_date"], "last_date": stats["last_date"], "rows": stats["rows"],
            "missing_values": stats["missing_values"], **extra}
    meta_path = path.with_name(path.stem + "_metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def load_metadata(path=RAW_DATA_PATH):
    meta_path = path.with_name(path.stem + "_metadata.json")
    return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None


def save_raw(df, path=RAW_DATA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collect Islamabad weather data")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download from Open-Meteo")
    dl.add_argument("--start", default=DEFAULT_START_DATE)
    dl.add_argument("--end", default=None)
    im = sub.add_parser("import", help="import a CSV instead")
    im.add_argument("--csv", required=True)
    args = parser.parse_args(argv)
    try:
        df = download_history(args.start, args.end) if args.command == "download" else import_csv(args.csv)
    except DataCollectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    path = save_raw(df)
    if args.command == "download":
        write_metadata(df, "Open-Meteo Historical Weather API (archive-api.open-meteo.com; reanalysis-based, e.g. ERA5)",
                       api_url=ARCHIVE_URL, daily_variables=DAILY_VARS, hourly_variables=HOURLY_VARS,
                       requested_start=args.start, requested_end=args.end)
    else:
        write_metadata(df, f"User-provided CSV: {Path(args.csv).name}")
    print(f"Saved raw data to {path}")
    for key, value in collection_stats(df).items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
