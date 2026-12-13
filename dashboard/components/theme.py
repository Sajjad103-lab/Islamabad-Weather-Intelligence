"""Page setup, CSS theme and first-run guard shared by all pages."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

CSS = """
<style>
.stApp {background: linear-gradient(160deg,#0a1628 0%,#0d2040 100%); color:#e8eef7;}
h1,h2,h3 {color:#ffffff;}
.card {background:rgba(20,45,85,.75); border:1px solid #1e4a7a; border-radius:12px;
       padding:14px 18px; margin-bottom:10px;}
.card .label {color:#8fb4d9; font-size:.8rem; text-transform:uppercase; letter-spacing:.05em;}
.card .value {color:#38d6f5; font-size:1.5rem; font-weight:700;}
.notice {border-left:4px solid #38d6f5; background:rgba(56,214,245,.08); padding:10px 14px;
         border-radius:6px; color:#cfe6f7; font-size:.9rem;}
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
