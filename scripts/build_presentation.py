"""Build docs/presentation/project_presentation.pptx from REAL results.
Run after `python -m src.pipeline all`:   python scripts/build_presentation.py
If results/figures are missing, those slides show a clear PENDING note (never fake numbers)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, RESULTS_DIR
from src.data_collection import load_metadata

NAVY, CYAN, WHITE, GREY = RGBColor(0x0A, 0x16, 0x28), RGBColor(0x38, 0xD6, 0xF5), RGBColor(255, 255, 255), RGBColor(0xC8, 0xD6, 0xE8)
DIAGRAMS = ROOT / "docs" / "diagrams"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def new_slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.9)).text_frame
    tb.text = title; r = tb.paragraphs[0].runs[0]; r.font.size, r.font.bold, r.font.color.rgb = Pt(32), True, CYAN
    if subtitle:
        p = tb.add_paragraph(); p.text = subtitle; p.runs[0].font.size, p.runs[0].font.color.rgb = Pt(16), GREY
    return s


def bullets(slide, items, left=0.7, top=1.7, width=12, size=20):
    tf = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5)).text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "•  " + item; p.space_after = Pt(10)
        p.runs[0].font.size, p.runs[0].font.color.rgb = Pt(size), WHITE


def picture(slide, path, left=1.0, top=1.5, max_w=11.3, max_h=5.6):
    path = Path(path)
    if not path.exists():
        bullets(slide, [f"PENDING: {path.name} not generated yet - run  python -m src.pipeline all"], top=3)
        return
    from PIL import Image
    w, h = Image.open(path).size
    scale = min(max_w / (w / 100), max_h / (h / 100))
    width, height = w / 100 * scale, h / 100 * scale
    slide.shapes.add_picture(str(path), Inches(left + (max_w - width) / 2), Inches(top), Inches(width), Inches(height))


def summary():
    f = RESULTS_DIR / "evaluation_summary.json"
    return json.loads(f.read_text()) if f.exists() else None


S = summary()
KF = json.loads((RESULTS_DIR / "key_findings.json").read_text()) if (RESULTS_DIR / "key_findings.json").exists() else None
META = load_metadata() or {}
table = pd.read_csv(RESULTS_DIR / "model_comparison.csv") if (RESULTS_DIR / "model_comparison.csv").exists() else None

s = new_slide("Islamabad Weather Intelligence", "Weather Prediction Using Markov Chains and Hidden Markov Models")
bullets(s, ["CS-344L Artificial Intelligence Lab · Group G-05 · BSCS-V Fall 2026 · Air University Islamabad",
            "Members: [fill in four names and roll numbers]"], top=2.5, size=20)

s = new_slide("Introduction and problem statement")
bullets(s, ["Daily weather shows persistence: today's state informs tomorrow's.",
            "Problem: estimate P(Sunny / Cloudy / Rainy) for the next N days for Islamabad.",
            "Infer the hidden weather state from humidity and pressure.",
            "Compare against a simple same-as-today baseline."])

s = new_slide("Objectives")
bullets(s, ["≥ 3 years of real daily data (Open-Meteo), 3 weather states",
            "Markov chain from scratch: counts, P, S0·Pⁿ, steady state",
            "HMM from scratch: π, A, B, Forward, Viterbi",
            "Chronological evaluation, seasonal analysis, Streamlit demo"])

s = new_slide("Dataset")
if S:
    bullets(s, [f"Source: {META.get('source', 'not recorded')}; retrieved {META.get('retrieved_utc', 'n/a')} UTC",
                f"Islamabad 33.6844°N, 73.0479°E · coverage {META.get('first_date', '?')} → {META.get('last_date', '?')} ({META.get('rows', '?')} records)",
                f"Training period: {S['train_period'][0]} → {S['train_period'][1]} ({S['train_days']} days)",
                f"Test period: {S['test_period'][0]} → {S['test_period'][1]} ({S['test_days']} days)",
                "Hourly humidity/pressure aggregated to daily means; missing values preserved"])
else:
    bullets(s, ["Source: Open-Meteo Historical Weather API · Islamabad", "PENDING: dataset statistics - run the pipeline"])

s = new_slide("Historical weather"); picture(s, FIGURES_DIR / "historical_temperature.png", top=1.4, max_h=2.7)
picture(s, FIGURES_DIR / "humidity_pressure.png", top=4.3, max_h=2.7)
s = new_slide("System architecture"); picture(s, DIAGRAMS / "system_architecture.png")
s = new_slide("Data preprocessing and classification"); picture(s, DIAGRAMS / "data_flow.png")
s = new_slide("Weather classification policy")
bullets(s, ["Sunny: WMO 0, 1", "Cloudy: 2, 3 (partly cloudy, overcast), 45, 48 (fog)",
            "Rainy: 51–57 drizzle, 61–67 rain, 80–82 showers, 95–99 thunderstorm",
            "Excluded (never relabelled): snow 71–77, 85, 86 and unknown codes"])

s = new_slide("Markov chain", "P(i,j) = N(i,j) / N(i,·)   ·   S₁ = S₀P   ·   Sₙ = S₀Pⁿ")
picture(s, FIGURES_DIR / "markov_state_diagram.png", top=2.0, max_h=5.0)
s = new_slide("Transition probability matrix"); picture(s, FIGURES_DIR / "markov_probabilities.png")
s = new_slide("Steady state:  πP = π"); picture(s, FIGURES_DIR / "steady_state.png")
s = new_slide("Next-day and N-day prediction")
picture(s, FIGURES_DIR / "prediction_next_day.png", left=0.3, max_w=6.2, max_h=4.5)
picture(s, FIGURES_DIR / "prediction_n_day.png", left=6.8, max_w=6.2, max_h=4.5)

s = new_slide("Hidden Markov model"); picture(s, DIAGRAMS / "hmm_architecture.png")
s = new_slide("Forward algorithm", "αₜ(j) = B(j,oₜ) · Σᵢ αₜ₋₁(i) A(i,j)   (scaled)")
bullets(s, ["Computes the likelihood P(observations | model) and filtered posteriors",
            "Scaling constants prevent underflow: log P = Σ log cₜ",
            "Likelihood is NOT a forecast; next-day distribution = posterior × A"], top=2.2)
s = new_slide("Viterbi algorithm", "δₜ(j) = maxᵢ[δₜ₋₁(i) + log A(i,j)] + log B(j,oₜ)")
bullets(s, ["Most probable hidden weather sequence via back-pointers and backtracking",
            "Verified against brute-force enumeration of all paths in unit tests"], top=2.2)
s = new_slide("Forward algorithm results"); picture(s, FIGURES_DIR / "forward_posterior.png")
s = new_slide("Viterbi decoding results"); picture(s, FIGURES_DIR / "viterbi_decoding.png")
s = new_slide("Learned HMM emission matrix"); picture(s, FIGURES_DIR / "hmm_emission.png")

s = new_slide("Seasonal analysis: Monsoon vs Winter")
picture(s, FIGURES_DIR / "seasonal_monsoon_matrix.png", left=0.3, max_w=6.2, max_h=4.5)
picture(s, FIGURES_DIR / "seasonal_winter_matrix.png", left=6.8, max_w=6.2, max_h=4.5)

s = new_slide("Seasonal comparison"); picture(s, FIGURES_DIR / "seasonal_comparison.png")
s = new_slide("Experimental setup")
bullets(s, ["Chronological 80/20 split, no shuffling; thresholds and parameters from training data only",
            "Next-day task: baseline, majority class, Markov chain, HMM (posterior × A)",
            "State-inference task: HMM Viterbi / filtering vs same-day label",
            "Metrics: accuracy, macro precision / recall / F1, confusion matrices"])

s = new_slide("Results and comparison")
if table is not None:
    rows, cols = len(table) + 1, 5
    shape = s.shapes.add_table(rows, cols, Inches(0.6), Inches(1.7), Inches(12.1), Inches(0.5 * rows))
    for j, h in enumerate(["Model", "Accuracy", "Precision", "Recall", "F1"]):
        shape.table.cell(0, j).text = h
    for i, r in enumerate(table.itertuples(index=False), start=1):
        vals = [r[0], f"{r[2]:.3f}", f"{r[3]:.3f}", f"{r[4]:.3f}", f"{r[5]:.3f}"]
        for j, v in enumerate(vals):
            shape.table.cell(i, j).text = str(v)
    for row in shape.table.rows:
        for c in row.cells:
            for p in c.text_frame.paragraphs:
                for run in p.runs: run.font.size = Pt(14)
else:
    bullets(s, ["PENDING: results table - run  python -m src.pipeline all"], top=3)
s = new_slide("Accuracy comparison"); picture(s, FIGURES_DIR / "accuracy_comparison.png")
s = new_slide("Per-class performance"); picture(s, FIGURES_DIR / "per_class_performance.png")

s = new_slide("Key findings (computed from the results)")
if KF:
    bullets(s, KF["discussion"][:4], size=13, top=1.5)
else:
    bullets(s, ["PENDING: run  python -m src.pipeline all"], top=3)
s = new_slide("Dashboard demonstration")
bullets(s, ["streamlit run dashboard/app.py", "Home · Historical · Markov · HMM · Prediction · Seasonal · Evaluation · About",
            "Every page computes from the real processed dataset - no hard-coded predictions"])
s = new_slide("Ethical considerations")
bullets(s, ["Educational project - probabilistic estimates, not official forecasts; not for safety-critical use",
            "Reanalysis data ≠ station observations; incomplete records can bias transitions",
            "Probabilities can be misread as guarantees; seasons behave differently",
            "Pakistani context: rely on the Pakistan Meteorological Department for warnings"], size=18)
s = new_slide("Limitations")
bullets(s, ["Few years of data; rare transitions poorly estimated", "First-order assumption; 3 coarse states",
            "Humidity/pressure discretised into terciles", "Seasonal matrices rest on limited transitions"])
s = new_slide("Conclusion and future work")
bullets(s, (KF["conclusion"] if KF else ["PENDING: run  python -m src.pipeline all"]) +
        ["Future: higher-order chains, more observations, Baum-Welch, station data"], size=16)

out = ROOT / "docs" / "presentation" / "project_presentation.pptx"
out.parent.mkdir(parents=True, exist_ok=True)
prs.save(out)
print("Saved", out, f"({len(prs.slides)} slides)")
