"""Page setup, CSS theme and first-run guard shared by all pages."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

CSS = """
<style>
:root {
    color-scheme: dark;
    --midnight: #07111f;
    --glass: rgba(15, 31, 52, .72);
    --glass-border: rgba(143, 180, 217, .14);
    --text: #e8f1fb;
    --muted: #91a7bf;
    --cyan: #54d9f4;
    --violet: #9c8bff;
}
html, body, [class*="css"] {
    font-family: Inter, "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp {
    color: var(--text);
    background:
        radial-gradient(ellipse at 82% 4%, rgba(86, 87, 190, .19), transparent 34%),
        radial-gradient(ellipse at 13% 38%, rgba(30, 153, 189, .12), transparent 35%),
        linear-gradient(145deg, #07111f 0%, #0a1729 52%, #0b1425 100%);
    background-attachment: fixed;
    background-size: 110% 110%, 110% 110%, 100% 100%;
    animation: ambient-drift 24s ease-in-out infinite;
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppViewContainer"] .main .block-container {
    max-width: 1440px;
    padding: 2.4rem 3.2rem 4rem;
}
h1, h2, h3 {color: #f4f8ff; letter-spacing: -.035em;}
h1 {
    font-size: clamp(2rem, 3.3vw, 2.85rem) !important;
    font-weight: 720 !important;
    line-height: 1.12 !important;
    text-shadow: 0 0 34px rgba(84, 217, 244, .15);
}
h2 {font-size: 1.55rem !important; font-weight: 650 !important;}
h3 {font-size: 1.15rem !important; font-weight: 620 !important;}
p, [data-testid="stCaptionContainer"] {color: #a9bad0;}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(9, 20, 36, .98), rgba(8, 17, 31, .96));
    border-right: 1px solid rgba(126, 166, 207, .12);
}
[data-testid="stSidebarNav"] {padding: 1.4rem .8rem .8rem;}
[data-testid="stSidebarNav"]::before {
    content: "ATMOSPHERIC INTELLIGENCE";
    display: block;
    padding: .5rem .85rem 1.05rem;
    color: #7088a2;
    font-size: .64rem;
    font-weight: 700;
    letter-spacing: .16em;
}
[data-testid="stSidebarNav"] a {
    min-height: 2.85rem;
    margin: .2rem 0;
    padding: .55rem .85rem;
    border: 1px solid transparent;
    border-radius: 12px;
    color: #9db0c7;
    transition: background .2s ease, color .2s ease, border-color .2s ease, transform .2s ease;
}
[data-testid="stSidebarNav"] a:hover {
    color: #effaff;
    background: rgba(84, 217, 244, .08);
    border-color: rgba(84, 217, 244, .12);
    transform: translateX(2px);
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    color: #eafaff;
    background: linear-gradient(105deg, rgba(48, 166, 197, .2), rgba(112, 93, 204, .12));
    border-color: rgba(84, 217, 244, .24);
    box-shadow: inset 3px 0 #54d9f4, 0 8px 26px rgba(19, 132, 166, .1);
}
.card, [data-testid="stMetric"], [data-testid="stPlotlyChart"],
[data-testid="stDataFrame"], [data-testid="stTable"] {
    background: linear-gradient(145deg, rgba(18, 38, 63, .78), rgba(12, 27, 47, .7));
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    box-shadow: 0 14px 38px rgba(0, 0, 0, .16), inset 0 1px rgba(255, 255, 255, .035);
    backdrop-filter: blur(18px);
}
.card {
    padding: 1.15rem 1.25rem;
    margin-bottom: .75rem;
    transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
}
.card:hover {
    transform: translateY(-3px);
    border-color: rgba(84, 217, 244, .3);
    box-shadow: 0 18px 42px rgba(0, 0, 0, .24), 0 0 28px rgba(61, 190, 219, .07);
}
.card .label {
    color: var(--muted);
    font-size: .72rem;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: .11em;
}
.card .value {
    margin-top: .42rem;
    color: #65def5;
    font-size: 1.45rem;
    font-weight: 720;
    letter-spacing: -.025em;
}
[data-testid="stMetric"] {
    min-height: 110px;
    padding: 1.05rem 1.2rem;
    transition: transform .2s ease, border-color .2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: rgba(84, 217, 244, .26);
}
[data-testid="stMetricLabel"] {color: var(--muted);}
[data-testid="stMetricValue"] {color: #65def5;}
[data-testid="stPlotlyChart"] {padding: .55rem; overflow: hidden;}
[data-testid="stDataFrame"], [data-testid="stTable"] {overflow: hidden;}
[data-testid="stExpander"] {
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    background: rgba(13, 28, 48, .58);
}
[data-testid="stTabs"] button {color: var(--muted);}
[data-testid="stTabs"] button[aria-selected="true"] {color: var(--cyan);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background: var(--cyan);}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {color: #c5d3e2;}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
    background: rgba(10, 23, 40, .78);
    border-color: rgba(143, 180, 217, .2);
    border-radius: 10px;
}
[data-testid="stSlider"] [role="slider"] {background: var(--cyan);}
.stButton > button, [data-testid="stDownloadButton"] > button {
    color: #eafaff;
    background: linear-gradient(110deg, rgba(35, 155, 184, .25), rgba(112, 93, 204, .22));
    border: 1px solid rgba(84, 217, 244, .25);
    border-radius: 11px;
    transition: transform .2s ease, box-shadow .2s ease;
}
.stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {
    color: white;
    border-color: rgba(84, 217, 244, .55);
    box-shadow: 0 0 24px rgba(84, 217, 244, .14);
    transform: translateY(-1px);
}
.notice {
    border: 1px solid rgba(84, 217, 244, .17);
    border-left: 3px solid var(--cyan);
    background: linear-gradient(100deg, rgba(84, 217, 244, .09), rgba(156, 139, 255, .06));
    padding: .9rem 1.05rem;
    border-radius: 12px;
    color: #c9dced;
    font-size: .9rem;
}
@keyframes ambient-drift {
    0%, 100% {background-position: 0% 0%, 0% 0%, 0% 0%;}
    50% {background-position: 4% 5%, -3% 3%, 0% 0%;}
}
@media (max-width: 900px) {
    [data-testid="stAppViewContainer"] .main .block-container {padding: 1.6rem 1.4rem 3rem;}
}
@media (max-width: 600px) {
    [data-testid="stAppViewContainer"] .main .block-container {padding: 1.2rem .9rem 2.5rem;}
    h1 {font-size: 1.8rem !important;}
    .card {padding: 1rem;}
}
</style>
"""
DISCLAIMER = ("Probabilistic estimate from historical patterns, not an official weather forecast. "
              "Educational project; do not use for safety-critical decisions.")


def setup_page(title, icon="🌦️"):
    st.set_page_config(page_title=f"{title} | Islamabad Weather Intelligence", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(f"{icon} {title}")


def notice(text):
    st.markdown(f'<div class="notice">{text}</div>', unsafe_allow_html=True)
