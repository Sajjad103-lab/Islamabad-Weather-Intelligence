import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.components.charts import matrix_heatmap, styled
from dashboard.components.data import get_results, require_data
from dashboard.components.theme import metric_cards, setup_page
from src.config import STATES

setup_page("Model Evaluation")
require_data()
results = get_results()
table = results["table"]
baseline, markov = table.set_index("Model")["Accuracy"].loc[["Same-as-today baseline", "Markov Chain"]]
change = (markov - baseline) * 100
metric_cards([("Markov accuracy", f"{markov:.1%}"), ("Baseline accuracy", f"{baseline:.1%}"),
              ("Accuracy difference", "0.00 pp · Tie" if change == 0 else f"{change:+.2f} pp"),
              ("Training days", f"{results['train_days']:,}"), ("Testing days", f"{results['test_days']:,}")])

left, right = st.columns([3, 2])
fig = px.bar(table, x="Model", y="Accuracy", text="Accuracy", color="Model",
             color_discrete_sequence=["#2979FF", "#00E5FF"])
fig.update_traces(texttemplate="%{y:.1%}", hovertemplate="%{x}<br>%{y:.2%}<extra></extra>")
fig.update_yaxes(range=[0, 1], tickformat=".0%")
fig.update_layout(showlegend=False)
left.plotly_chart(styled(fig, "Chronological holdout accuracy"))
gauges = make_subplots(rows=1, cols=2, specs=[[{"type": "indicator"}, {"type": "indicator"}]])
for i, (name, value, color) in enumerate((("Baseline", baseline, "#2979FF"), ("Markov", markov, "#00E5FF")), start=1):
    gauges.add_trace(go.Indicator(mode="gauge+number", value=value * 100, title=dict(text=name),
                                  number=dict(suffix="%", valueformat=".1f"),
                                  gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=color), bgcolor="#071218")),
                     row=1, col=i)
right.plotly_chart(styled(gauges, "Accuracy on a 0–100% scale"))

periods = pd.DataFrame([
    ("Training", *results["train_period"]), ("Testing", *results["test_period"])
], columns=["Period", "First day", "Last day"])
fig = px.timeline(periods, x_start="First day", x_end="Last day", y="Period", color="Period",
                  color_discrete_map={"Training": "#2979FF", "Testing": "#00FFC6"})
fig.update_yaxes(autorange="reversed")
fig.update_layout(showlegend=False)
st.plotly_chart(styled(fig, "Training and testing periods", 245))
st.dataframe(table.style.format({"Accuracy": "{:.1%}"}), hide_index=True)
st.caption("Both models are scored on the same consecutive, classified test dates.")

name = st.selectbox("Model for class-level results", table["Model"].tolist(), index=1)
actual = pd.Series(results["next_day_actual"], name="Actual")
predicted = pd.Series(results["next_day_predictions"][name], name="Predicted")
counts = pd.crosstab(actual, predicted).reindex(index=STATES, columns=STATES, fill_value=0)
left, right = st.columns([3, 2])
confusion = matrix_heatmap(counts, f"Confusion matrix · {name}", x_title="Predicted state", percent=False)
confusion.update_yaxes(title="Actual state")
left.plotly_chart(confusion)
class_metrics = []
for state in STATES:
    correct = counts.loc[state, state]
    prediction_count = counts[state].sum()
    actual_count = counts.loc[state].sum()
    class_metrics.append({
        "State": state,
        "Precision": correct / prediction_count if prediction_count else float("nan"),
        "Recall": correct / actual_count if actual_count else float("nan"),
        "F1": 2 * correct / (prediction_count + actual_count) if prediction_count + actual_count else float("nan"),
        "Support": actual_count,
    })
right.subheader("Per-state performance")
right.dataframe(pd.DataFrame(class_metrics).style.format({
    "Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.1%}"
}, na_rep="—"), hide_index=True)