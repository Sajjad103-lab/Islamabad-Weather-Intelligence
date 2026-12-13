"""Matplotlib figures shared by the dashboard, notebook and report (state diagram etc.)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import STATES

NODE_COLORS = {"Sunny": "#f5b335", "Cloudy": "#8da2b8", "Rainy": "#3d8bfd"}


def plot_matrix_heatmap(matrix, title, percent=False, labels=STATES, ax=None):
    """Heatmap of a count or probability matrix (rows = today, columns = tomorrow)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 3.8))
    data = np.asarray(matrix, dtype=float)
    shown = data * 100 if percent else data
    sns.heatmap(shown, annot=True, fmt=".1f" if percent else ".0f", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax, linewidths=0.5)
    ax.set_title(title + (" (%)" if percent else ""))
    ax.set_xlabel("Tomorrow"); ax.set_ylabel("Today")
    return ax.figure


def plot_state_diagram(P, title="State transition diagram", states=STATES, min_prob=0.005):
    """Directed weighted graph; edge width ~ probability; self-loop shown in the node label."""
    P = np.asarray(P, dtype=float)
    G = nx.DiGraph()
    G.add_nodes_from(states)
    for i, a in enumerate(states):
        for j, b in enumerate(states):
            if i != j and P[i, j] >= min_prob:
                G.add_edge(a, b, p=P[i, j])
    pos = {"Sunny": (0, 1), "Cloudy": (-1.1, -0.6), "Rainy": (1.1, -0.6)}
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    nx.draw_networkx_nodes(G, pos, node_size=4200, node_color=[NODE_COLORS[s] for s in G.nodes], ax=ax)
    labels = {s: f"{s}\nstay {P[i, i]:.0%}" for i, s in enumerate(states)}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, font_weight="bold", ax=ax)
    widths = [1 + 9 * G[u][v]["p"] for u, v in G.edges]
    style = "arc3,rad=0.18"
    nx.draw_networkx_edges(G, pos, width=widths, arrows=True, arrowsize=22, node_size=4200,
                           connectionstyle=style, edge_color="#34495e", ax=ax)
    nx.draw_networkx_edge_labels(G, pos, edge_labels={e: f"{G[e[0]][e[1]]['p']:.0%}" for e in G.edges},
                                 connectionstyle=style, font_size=9, ax=ax, label_pos=0.35)
    ax.set_title(title); ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.2, 1.6); ax.axis("off")
    return fig
