"""Plotly charts (dark theme)."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.config import STATES

COLORS = {"Sunny": "#f5b335", "Cloudy": "#9baec4", "Rainy": "#4b9df5"}
LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#c7d7e8", size=12),
    title_font=dict(size=17, color="#edf5ff"),
    margin=dict(l=18, r=18, t=54, b=18),
    xaxis=dict(gridcolor="rgba(143,180,217,.10)", zerolinecolor="rgba(143,180,217,.12)"),
    yaxis=dict(gridcolor="rgba(143,180,217,.10)", zerolinecolor="rgba(143,180,217,.12)"),
    hoverlabel=dict(bgcolor="#10243a", bordercolor="#54d9f4", font=dict(color="#edf5ff")),
)


def line_chart(df, column, title, y_label):
    fig = px.line(df, x="date", y=column, title=title, labels={column: y_label, "date": "Date"})
    fig.update_traces(line_color="#38d6f5")
    return fig.update_layout(**LAYOUT)


def precipitation_chart(df):
    fig = px.bar(df, x="date", y="precipitation", title="Daily precipitation (mm)")
    fig.update_traces(marker_color="#3d8bfd")
    return fig.update_layout(**LAYOUT)


def state_distribution_chart(counts, title="Weather-state distribution"):
    fig = px.bar(x=counts.index, y=counts.values, color=counts.index, color_discrete_map=COLORS,
                 labels={"x": "State", "y": "Days"}, title=title)
    return fig.update_layout(showlegend=False, **LAYOUT)


def matrix_heatmap(matrix, title, percent=True, labels=STATES):
    z = np.asarray(matrix, dtype=float) * (100 if percent else 1)
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, colorscale="Blues", text=np.round(z, 1),
                               texttemplate="%{text}", hovertemplate="%{y} → %{x}: %{z:.1f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Today")
    fig.update_xaxes(title="Tomorrow")
    return fig.update_layout(title=title, **LAYOUT)


def probability_bars(distribution, title, labels=STATES):
    fig = px.bar(x=labels, y=np.asarray(distribution) * 100, color=labels, color_discrete_map=COLORS,
                 labels={"x": "State", "y": "Probability (%)"}, title=title)
    return fig.update_layout(showlegend=False, yaxis_range=[0, 100], **LAYOUT)


def multi_day_chart(dates, distributions, title):
    fig = go.Figure()
    for i, s in enumerate(STATES):
        fig.add_bar(x=dates, y=distributions[:, i] * 100, name=s, marker_color=COLORS[s])
    return fig.update_layout(barmode="group", title=title, yaxis_title="Probability (%)", **LAYOUT)


def probability_trend_chart(dates, distributions, title):
    fig = go.Figure()
    for i, state in enumerate(STATES):
        fig.add_scatter(x=dates, y=distributions[:, i] * 100, mode="lines+markers",
                        name=state, line_color=COLORS[state])
    return fig.update_layout(title=title, yaxis_title="Probability (%)",
                             yaxis_range=[0, 100], **LAYOUT)


def predicted_state_chart(dates, distributions, title):
    states = np.asarray(STATES)[np.asarray(distributions).argmax(axis=1)]
    fig = go.Figure(go.Scatter(x=dates, y=states, mode="lines+markers", line_shape="hv",
                               line_color="#38d6f5", marker_size=11, showlegend=False))
    fig.update_yaxes(categoryorder="array", categoryarray=STATES)
    return fig.update_layout(title=title, yaxis_title="Most probable state", **LAYOUT)


def comparison_chart(table, metric="Accuracy"):
    fig = px.bar(table, x="Model", y=metric, color="Task", title=f"{metric} by model")
    return fig.update_layout(yaxis_range=[0, 1], **LAYOUT)


def per_class_chart(per_class, title):
    long = per_class.reset_index().melt(id_vars="index", value_vars=["precision", "recall", "f1"])
    fig = px.bar(long, x="index", y="value", color="variable", barmode="group", title=title,
                 labels={"index": "State", "value": "Score"})
    return fig.update_layout(yaxis_range=[0, 1], **LAYOUT)


def state_diagram_interactive(P, title="Interactive state transition diagram"):
    """Plotly directed graph: arrow width ~ probability, hover shows the exact probability."""
    P = np.asarray(P, dtype=float)
    pos = {"Sunny": (0, 1), "Cloudy": (-1.1, -0.6), "Rainy": (1.1, -0.6)}
    fig = go.Figure()
    hover_x, hover_y, hover_text = [], [], []
    for i, a in enumerate(STATES):
        for j, b in enumerate(STATES):
            if i == j or P[i, j] < 0.005:
                continue
            (x0, y0), (x1, y1) = pos[a], pos[b]
            dx, dy = x1 - x0, y1 - y0
            norm = (dx ** 2 + dy ** 2) ** 0.5
            ox, oy = -dy / norm * 0.09, dx / norm * 0.09          # shift so A->B and B->A do not overlap
            sx, sy = x0 + 0.22 * dx + ox, y0 + 0.22 * dy + oy
            ex, ey = x0 + 0.78 * dx + ox, y0 + 0.78 * dy + oy
            fig.add_annotation(x=ex, y=ey, ax=sx, ay=sy, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowwidth=1 + 8 * P[i, j], arrowcolor="#38d6f5")
            hover_x.append((sx + ex) / 2); hover_y.append((sy + ey) / 2)
            hover_text.append(f"{a} → {b}: {P[i, j]:.1%}")
    fig.add_trace(go.Scatter(x=hover_x, y=hover_y, mode="markers+text", text=[t.split(": ")[1] for t in hover_text],
                             textposition="top center", hovertext=hover_text, hoverinfo="text",
                             marker=dict(size=14, opacity=0.01), showlegend=False))
    fig.add_trace(go.Scatter(x=[pos[s][0] for s in STATES], y=[pos[s][1] for s in STATES], mode="markers+text",
                             text=[f"{s}<br>stay {P[i, i]:.0%}" for i, s in enumerate(STATES)],
                             marker=dict(size=70, color=[COLORS[s] for s in STATES]), textfont=dict(color="black", size=11),
                             hovertext=[f"{s}: stays {P[i, i]:.1%}" for i, s in enumerate(STATES)], hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False, range=[-1.7, 1.7]); fig.update_yaxes(visible=False, range=[-1.2, 1.5])
    return fig.update_layout(title=title, height=460, **LAYOUT)


def forward_viterbi_chart(alpha, path, labels):
    """Filtered posteriors (Forward) as lines with the Viterbi path on a second panel."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
                        subplot_titles=("Forward: filtered posterior", "Viterbi decoded state"))
    for i, s in enumerate(STATES):
        fig.add_trace(go.Scatter(x=labels, y=alpha[:, i] * 100, name=s, mode="lines+markers", line_color=COLORS[s]), row=1, col=1)
    fig.add_trace(go.Scatter(x=labels, y=[STATES[i] for i in path], mode="lines+markers", line_shape="hv", showlegend=False,
                             line_color="#38d6f5"), row=2, col=1)
    fig.update_yaxes(title_text="%", row=1, col=1); fig.update_yaxes(categoryorder="array", categoryarray=STATES, row=2, col=1)
    return fig.update_layout(height=520, **LAYOUT)
