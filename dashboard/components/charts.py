"""Shared scientific charts based on the dashboard's real model outputs."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.config import STATES

COLORS = dict(zip(STATES, ("#00E5FF", "#00FFC6", "#629CFF")))
SCALE = [(0, "#071218"), (.35, "#11436A"), (.7, "#00A9C4"), (1, "#00FFC6")]
LAYOUT = dict(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E6F1FF", size=12),
    title_font=dict(family="Space Grotesk, sans-serif", size=17),
    margin=dict(l=24, r=24, t=58, b=34), hoverlabel=dict(bgcolor="#071218"),
    legend=dict(orientation="h", y=-.19),
)


def styled(fig, title, height=320):
    fig.update_xaxes(gridcolor="rgba(130,153,168,.15)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(130,153,168,.15)", zeroline=False)
    return fig.update_layout(title=dict(text=title, x=.045), height=height, **LAYOUT)


def matrix_heatmap(matrix, title, rows=STATES, columns=STATES, x_title="Next state", percent=True):
    values = np.asarray(matrix)
    fig = go.Figure(go.Heatmap(
        z=values, x=columns, y=rows, colorscale=SCALE, zmin=0, zmax=1 if percent else None,
        texttemplate="%{z:.1%}" if percent else "%{z}",
        hovertemplate="%{y} → %{x}<br>%{z:.1%}<extra></extra>" if percent
        else "%{y} → %{x}<br>%{z} days<extra></extra>",
        colorbar=dict(tickformat=".0%" if percent else None),
    ))
    fig.update_yaxes(autorange="reversed", title="From state")
    fig.update_xaxes(title=x_title)
    return styled(fig, title)


def probability_chart(frame, title, stacked=False):
    fig = px.area(frame, color_discrete_map=COLORS) if stacked else px.line(
        frame, markers=True, color_discrete_map=COLORS)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Probability")
    fig.update_xaxes(title=None)
    fig.update_layout(legend_title_text="")
    return styled(fig, title)


def probability_bars(values, title):
    fig = go.Figure(go.Bar(x=STATES, y=values, marker_color=list(COLORS.values()),
                           texttemplate="%{y:.1%}", hovertemplate="%{x}<br>%{y:.1%}<extra></extra>"))
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    return styled(fig, title, 245)