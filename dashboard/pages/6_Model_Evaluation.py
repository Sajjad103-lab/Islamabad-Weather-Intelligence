import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard.components.charts import comparison_chart, matrix_heatmap, per_class_chart
from dashboard.components.data import get_results, require_data
from dashboard.components.theme import notice, setup_page
from src.config import STATES

setup_page("Model Evaluation", "📊")
require_data()
res = get_results()
st.write(f"**Training:** {res['train_period'][0]} → {res['train_period'][1]} ({res['train_days']} days) · "
         f"**Testing:** {res['test_period'][0]} → {res['test_period'][1]} ({res['test_days']} days). "
         "Chronological split, no shuffling; thresholds and parameters are fitted on training data only.")
fmt = {c: "{:.3f}" for c in ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]}
st.dataframe(res["table"].style.format(fmt))
st.caption("Next-day forecast rows predict tomorrow's state; state-inference rows label the same day from humidity/pressure. "
           "They are different tasks and should not be compared directly.")
st.plotly_chart(comparison_chart(res["table"]))
model = st.selectbox("Model details", list(res["metrics"]))
m = res["metrics"][model]
a, b = st.columns(2)
a.plotly_chart(matrix_heatmap(m["confusion_matrix"], f"Confusion matrix: {model}", percent=False, labels=STATES))
b.plotly_chart(per_class_chart(m["per_class"], "Per-class precision / recall / F1"))
st.dataframe(m["per_class"].style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}))
if m["classes_missing_in_test"]:
    st.warning(f"Classes absent from the test set (excluded from macro averages): {m['classes_missing_in_test']}")
notice("Values are computed live from your dataset; nothing is hard-coded. Interpret differences cautiously on a "
       "small test set.")
