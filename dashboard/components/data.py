"""Cached data/model loading + first-run guard."""
from src.config import processed_path
import streamlit as st

from src.evaluation import evaluate_models
from src.markov.transition_matrix import MarkovChain
from src.preprocessing import calendar_state_sequence, load_processed

SETUP_HELP = """**No processed dataset yet.** Run these in the project folder, then refresh:
```
python -m src.data_collection download
python -m src.pipeline preprocess
```
If the API is unreachable: `python -m src.data_collection import --csv yourfile.csv`."""


def _mtime():
    return processed_path().stat().st_mtime if processed_path().exists() else 0


@st.cache_data
def _load(mtime):
    return load_processed()


@st.cache_resource
def _results(mtime):
    return evaluate_models(load_processed())


@st.cache_resource
def _full_chain(mtime):
    return MarkovChain().fit(calendar_state_sequence(load_processed()))


def require_data():
    """Return the processed DataFrame or show setup help and stop the page."""
    if not processed_path().exists():
        st.warning(SETUP_HELP)
        st.stop()
    return _load(_mtime())


def get_results():
    return _results(_mtime())


def get_full_chain():
    """Markov chain fitted on ALL data (used for demos; evaluation uses the train split only)."""
    return _full_chain(_mtime())
