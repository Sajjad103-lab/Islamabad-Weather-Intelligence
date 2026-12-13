"""Map Open-Meteo (WMO) weather codes to Sunny / Cloudy / Rainy.

Documented policy
-----------------
* 0, 1            clear / mainly clear         -> Sunny
* 2               partly cloudy                -> Cloudy
* 3               overcast                     -> Cloudy
* 45, 48          fog / rime fog               -> Cloudy  (no precipitation, sky obscured)
* 51-57           drizzle (incl. freezing)     -> Rainy
* 61-67           rain (incl. freezing rain)   -> Rainy
* 80-82           rain showers                 -> Rainy
* 95, 96, 99      thunderstorm (+hail)         -> Rainy
* 71-77, 85, 86   snow / snow showers          -> EXCLUDED (None). Snow is not part of the
                                                 3-state model and is extremely rare in Islamabad.
* anything else   unknown / missing code       -> EXCLUDED (None)

Excluded days keep weather_state = NaN. They are never silently relabelled, and no
transition is counted across them (see markov.transition_matrix.count_transitions).
"""
import pandas as pd

SUNNY, CLOUDY, RAINY = "Sunny", "Cloudy", "Rainy"

CODE_GROUPS = {
    "Clear sky": ([0, 1], SUNNY),
    "Partly cloudy": ([2], CLOUDY),
    "Overcast": ([3], CLOUDY),
    "Fog": ([45, 48], CLOUDY),
    "Drizzle": ([51, 53, 55, 56, 57], RAINY),
    "Rain": ([61, 63, 65, 66, 67], RAINY),
    "Showers": ([80, 81, 82], RAINY),
    "Thunderstorm": ([95, 96, 99], RAINY),
    "Snow": ([71, 73, 75, 77, 85, 86], None),
}
_LOOKUP = {code: state for codes, state in CODE_GROUPS.values() for code in codes}


def classify_weather_code(code):
    """Return 'Sunny', 'Cloudy', 'Rainy', or None if the code is excluded/unknown."""
    if code is None or pd.isna(code):
        return None
    try:
        return _LOOKUP.get(int(code))
    except (TypeError, ValueError):
        return None


def describe_code(code):
    """Name of the group a code belongs to ('Unknown' if unsupported)."""
    if code is None or pd.isna(code):
        return "Missing"
    for name, (codes, _) in CODE_GROUPS.items():
        if int(code) in codes:
            return name
    return "Unknown"


def classify_series(codes):
    """Classify a Series of codes. Returns (states Series, report dict)."""
    states = codes.map(classify_weather_code)
    excluded = codes[states.isna()]
    report = {
        "total_days": int(len(codes)),
        "classified_days": int(states.notna().sum()),
        "excluded_days": int(len(excluded)),
        "excluded_code_counts": {str(k): int(v) for k, v in excluded.value_counts(dropna=False).items()},
    }
    return states, report
