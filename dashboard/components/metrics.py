import streamlit as st


def metric_card(label, value):
    st.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div></div>',
                unsafe_allow_html=True)
