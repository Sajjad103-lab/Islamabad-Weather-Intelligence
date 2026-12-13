"""Write REAL_DATA_RESULTS.md and outputs/results/key_findings.json from real experiment outputs."""
import json
from datetime import date

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR, STATES
from src.data_collection import load_metadata
from src.evaluation import evaluate_models
from src.findings import findings
from src.markov.steady_state import steady_state_distribution
from src.seasonal_analysis import compare_seasons


def _md_matrix(M, rows=STATES, cols=STATES, pct=True):
    head = "| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    body = "".join(f"| {r} | " + " | ".join(f"{v:.1%}" if pct else f"{int(v)}" for v in row) + " |\n" for r, row in zip(rows, M))
    return head + body


def build(df, path=None, results=None, prep_report=None):
    res = results or evaluate_models(df)
    comp = compare_seasons(df)
    meta = load_metadata() or {}
    if prep_report is None and (RESULTS_DIR / "preprocessing_report.json").exists():
        prep_report = json.loads((RESULTS_DIR / "preprocessing_report.json").read_text())
    text = findings(res, comp, meta)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "key_findings.json").write_text(json.dumps(text, indent=2))

    pi, ok, it = steady_state_distribution(res["markov"].P)
    note = ""
    if not ok:
        pi, ok, it = steady_state_distribution(res["markov"].P, lazy=True); note = " (lazy chain (P+I)/2 used because plain iteration did not converge)"
    counts = df["weather_state"].value_counts().reindex(STATES, fill_value=0)
    out = [f"# Real data results\n\nGenerated automatically on {date.today()} by `python -m src.pipeline summary` from the processed dataset. "
           "Nothing in this file is typed by hand.\n",
           "## 1-3. Data provider, retrieval and coverage\n",
           f"- Provider: {meta.get('source', 'not recorded')}\n- Retrieved (UTC): {meta.get('retrieved_utc', 'not recorded')}\n"
           f"- Location: lat {meta.get('latitude', '33.6844')}, lon {meta.get('longitude', '73.0479')}, timezone {meta.get('timezone', 'Asia/Karachi')}\n"
           f"- Dataset coverage: {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}\n",
           "## 4-5. Records and missing values\n"]
    out.append(f"- Valid daily records after cleaning: {len(df)}; days with a valid weather state: {int(df['weather_state'].notna().sum())}\n")
    if prep_report:
        out.append(f"- Duplicate dates dropped: {prep_report['duplicate_dates_dropped']}; invalid dates dropped: {prep_report['invalid_dates_dropped']}; "
                   f"missing calendar days: {prep_report['missing_calendar_days']}; excluded weather codes: {prep_report['state_classification']['excluded_days']}\n")
    out.append("\n| Column | Missing values |\n|---|---|\n" + "".join(f"| {c} | {int(df[c].isna().sum())} |\n" for c in df.columns))
    out.append("\n## 6. Weather-state distribution\n\n| State | Days | Share |\n|---|---|---|\n" +
               "".join(f"| {s} | {int(counts[s])} | {counts[s] / counts.sum():.1%} |\n" for s in STATES))
    out.append(f"\n## 7. Markov transition matrix (training period {res['train_period'][0]} to {res['train_period'][1]})\n\n" +
               _md_matrix(res["markov"].P) + "\nCounts:\n\n" + _md_matrix(res["markov"].counts, pct=False))
    out.append(f"\n## 8. Steady-state distribution\n\n" + ", ".join(f"{s}: {p:.1%}" for s, p in zip(STATES, pi)) +
               f" (converged: {ok}, iterations: {it}){note}\n")
    for season in ("Monsoon", "Winter"):
        r = comp[season]
        out.append(f"\n## 9. {season} matrix ({r['n_days']} days, {r['n_transitions']} transitions)\n\n" + _md_matrix(r["P"]))
    out.append("\n## 10-11. Evaluation on the chronological test set\n\n"
               f"Training: {res['train_period'][0]} to {res['train_period'][1]} ({res['train_days']} days). "
               f"Testing: {res['test_period'][0]} to {res['test_period'][1]} ({res['test_days']} days). "
               "All next-day models are scored on exactly the same test days.\n\n"
               "| Model | Task | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Samples |\n|---|---|---|---|---|---|---|\n" +
               "".join(f"| {r.Model} | {r.Task} | {r.Accuracy:.3f} | {r._4:.3f} | {r._5:.3f} | {r._6:.3f} | {r.Samples} |\n"
                       for r in res["table"].itertuples()))
    out.append("\n### Key findings (computed from the numbers above)\n\n" + "".join(f"- {t}\n" for t in text["discussion"]))
    out.append("\n## 12. Generated figures\n\n" + ("".join(f"- `{p.relative_to(PROJECT_ROOT)}`\n" for p in sorted(FIGURES_DIR.glob("*.png")))
                                                     or "(none - run `python -m src.pipeline figures`)\n"))
    out.append("\n## 13. Limitations\n\n- Open-Meteo historical data is reanalysis-based, not official station data.\n"
               "- Few years of data; seasonal matrices rest on limited transitions.\n- First-order Markov model with three coarse states.\n"
               "- Outputs are probabilistic estimates, not official forecasts.\n")
    target = path or PROJECT_ROOT / "REAL_DATA_RESULTS.md"
    target.write_text("\n".join(out), encoding="utf-8")
    return target
