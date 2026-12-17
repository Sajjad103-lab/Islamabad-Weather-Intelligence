"""Interactive 3D visualization of fitted transition probabilities."""
import numpy as np
import plotly.graph_objects as go

from dashboard.components.charts import COLORS, styled
from src.config import STATES

POSITIONS = np.array([[0, 1.18, .33], [-1.12, -.65, -.18], [1.12, -.65, .12]])
AXIS = dict(visible=False, range=[-1.55, 1.55], showbackground=False)


def transition_network(matrix, selected=None, title="State transition network", animate=True):
    """Show nonzero directed edges, including diagonal self transitions."""
    fig = go.Figure()
    paths = []
    steps = np.linspace(0, 1, 28)
    for i, source in enumerate(STATES):
        for j, target in enumerate(STATES):
            probability = matrix[i, j]
            if probability <= 0:
                continue
            a, b = POSITIONS[i], POSITIONS[j]
            if i == j:
                angle = steps * 2 * np.pi
                outward = a.copy()
                outward[2] = 0
                outward /= np.linalg.norm(outward)
                side = np.array([-outward[1], outward[0], 0])
                path = a + (.32 * (1 - np.cos(angle)))[:, None] * outward + (.25 * np.sin(angle))[:, None] * side
            else:
                delta = b - a
                side = np.array([-delta[1], delta[0], 0])
                offset = .15 * side / np.linalg.norm(side) + np.array([0, 0, .42])
                path = a + steps[:, None] * delta + np.sin(np.pi * steps)[:, None] * offset
            paths.append(path)
            color = COLORS[source]
            focused = selected is None or selected == source
            hover = f"{source} → {target}<br>{probability:.1%}"
            fig.add_trace(go.Scatter3d(x=path[:, 0], y=path[:, 1], z=path[:, 2], mode="lines",
                                       line=dict(color=color, width=2 + 10 * probability),
                                       opacity=.86 if focused else .23, text=[hover] * len(path),
                                       hovertemplate="%{text}<extra></extra>"))
            tip = path[20]
            direction = path[21] - path[19]
            direction /= np.linalg.norm(direction)
            fig.add_trace(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]], u=[direction[0]], v=[direction[1]], w=[direction[2]],
                                  anchor="tip", sizemode="absolute", sizeref=.16, showscale=False,
                                  colorscale=[[0, color], [1, color]], opacity=.9 if focused else .25,
                                  hoverinfo="skip"))
    halo = len(fig.data)
    for size, opacity in ((50, .12), (34, .19)):
        fig.add_trace(go.Scatter3d(x=POSITIONS[:, 0], y=POSITIONS[:, 1], z=POSITIONS[:, 2], mode="markers",
                                   marker=dict(size=size, color=list(COLORS.values()), opacity=opacity), hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=POSITIONS[:, 0], y=POSITIONS[:, 1], z=POSITIONS[:, 2], mode="markers+text",
                               marker=dict(size=[21 if state == selected else 15 for state in STATES],
                                           color=list(COLORS.values()), line=dict(width=2, color="#E6F1FF")),
                               text=STATES, textposition="top center",
                               customdata=[f"Persistence {p:.1%}" for p in np.diag(matrix)],
                               hovertemplate="%{text}<br>%{customdata}<extra></extra>"))
    if animate and paths:
        points = np.asarray(paths)
        particle = len(fig.data)
        fig.add_trace(go.Scatter3d(x=points[:, 0, 0], y=points[:, 0, 1], z=points[:, 0, 2], mode="markers",
                                   marker=dict(size=4, color="#E6F1FF"), hoverinfo="skip"))
        fig.frames = [go.Frame(data=[go.Scatter3d(x=points[:, step, 0], y=points[:, step, 1],
                                                z=points[:, step, 2]),
                                     go.Scatter3d(marker=dict(size=50 + 5 * np.sin(2 * angle)))],
                               traces=[particle, halo],
                               layout=dict(scene_camera_eye=dict(x=.9 * np.sin(angle), y=-1.46 * np.cos(angle), z=1.36)))
                      for step, angle in enumerate(np.linspace(0, 2 * np.pi, len(steps), endpoint=False))]
        fig.update_layout(updatemenus=[dict(type="buttons", direction="right", x=.04, y=.04,
            bgcolor="#0A1921", bordercolor="#2979FF", font=dict(color="#E6F1FF"),
            buttons=[dict(label="Play motion", method="animate",
                          args=[None, dict(fromcurrent=True, frame=dict(duration=160, redraw=True))]),
                     dict(label="Pause", method="animate",
                          args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])])
    fig.update_layout(showlegend=False, uirevision="weather-network",
                      scene=dict(xaxis=AXIS, yaxis=AXIS, zaxis=AXIS, aspectmode="cube",
                                 bgcolor="rgba(0,0,0,0)", dragmode="orbit",
                                 camera=dict(eye=dict(x=.0, y=-1.46, z=1.36))))
    return styled(fig, title, 495)