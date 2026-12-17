"""Shared navigation, typography, and dashboard components."""
from html import escape
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitAPIException

from src.config import processed_path

DISCLAIMER = "Model predictions are probabilistic estimates and are not official weather forecasts."
PAGES = (
    ("app.py", "Weather overview", ":material/dashboard:"),
    ("pages/2_Markov_Chain.py", "Markov Chain", ":material/hub:"),
    ("pages/3_Hidden_Markov_Model.py", "Hidden Markov Model", ":material/account_tree:"),
    ("pages/5_Seasonal_Analysis.py", "Seasonal Analysis", ":material/calendar_month:"),
    ("pages/6_Model_Evaluation.py", "Model Evaluation", ":material/monitoring:"),
)


def setup_page(title, icon=":material/air:"):
    """Render the shared layout and collapsible Streamlit sidebar."""
    st.set_page_config(page_title=title, page_icon=icon, layout="wide", initial_sidebar_state="auto")
    st.markdown(Path(__file__).with_name("theme.css").read_text(encoding="utf-8"), unsafe_allow_html=True)
    title = "Weather overview" if title == "Islamabad Weather Intelligence" else title
    status = "Dataset ready" if processed_path().is_file() else "Dataset missing"
    with st.sidebar:
        st.markdown('<div class="site-brand"><span>◈</span><div>ISLAMABAD<small>WEATHER INTELLIGENCE</small></div></div>',
                    unsafe_allow_html=True)
        for path, label, symbol in PAGES:
            try:
                st.page_link(path, label=label, icon=symbol)
            except StreamlitAPIException:
                # A page can also be launched as a standalone Streamlit script.
                if label == title:
                    st.write(label)
        st.caption(status)
    state_class = "status" if status == "Dataset ready" else "status missing"
    st.markdown(f'<div class="page-bar"><span>ISLAMABAD, PK</span>'
                f'<span class="{state_class}">{status}</span></div>', unsafe_allow_html=True)
    st.title(title)


def metric_cards(items):
    """Render a responsive row of escaped label and value pairs."""
    cards = "".join(
        f'<div class="metric-tile"><span>{escape(label)}</span><strong>{escape(str(value))}</strong></div>'
        for label, value in items
    )
    st.markdown(f'<div class="metric-grid">{cards}</div>', unsafe_allow_html=True)


def notice(text):
    st.info(text)