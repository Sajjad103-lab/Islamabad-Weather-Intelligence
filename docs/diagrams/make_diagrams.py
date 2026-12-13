"""Generate the structural diagrams (PNG) with Matplotlib: python docs/diagrams/make_diagrams.py
The Markov state diagrams with probabilities come from real results: python -m src.pipeline figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
NAVY, CYAN, BLUE, GREY = "#0d2040", "#38d6f5", "#3d8bfd", "#e8eef7"


def draw(name, title, boxes, arrows, size=(11, 5)):
    """boxes: {key: (x, y, w, h, text, color)}  arrows: [(from_key, to_key, label)]"""
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold")
    for x, y, w, h, text, color in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=color, ec=NAVY, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5,
                color="white" if color in (NAVY, BLUE) else "black")
    for a, b, label in arrows:
        xa, ya, wa, ha = boxes[a][:4]; xb, yb, wb, hb = boxes[b][:4]
        if abs((xa + wa / 2) - (xb + wb / 2)) >= abs((ya + ha / 2) - (yb + hb / 2)):   # horizontal link
            start = (xa + wa if xb > xa else xa, ya + ha / 2); end = (xb if xb > xa else xb + wb, yb + hb / 2)
        else:                                                                           # vertical link
            start = (xa + wa / 2, ya if yb < ya else ya + ha); end = (xb + wb / 2, yb + hb if yb < ya else yb)
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.4))
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 2.5, label, fontsize=7.5, ha="center", color=NAVY)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight"); plt.close(fig)


draw("system_architecture.png", "System architecture", {
    "api": (2, 62, 18, 22, "Open-Meteo\nHistorical API\n/ user CSV", GREY),
    "dc": (26, 62, 18, 22, "data_collection.py\nraw CSV", CYAN),
    "pp": (50, 62, 18, 22, "preprocessing.py\nweather_states.py\ncleaned CSV", CYAN),
    "mc": (74, 74, 24, 16, "Markov chain\n(src/markov)", BLUE),
    "hmm": (74, 52, 24, 16, "HMM: Forward, Viterbi\n(src/hmm)", BLUE),
    "se": (50, 30, 18, 16, "seasonal_analysis.py", CYAN),
    "ev": (74, 28, 24, 16, "evaluation.py\n(chronological split)", CYAN),
    "out": (26, 6, 24, 16, "outputs/results\noutputs/figures", GREY),
    "ui": (62, 4, 36, 16, "Streamlit dashboard (8 pages)\ndashboard/app.py", NAVY),
}, [("api", "dc", ""), ("dc", "pp", ""), ("pp", "mc", ""), ("pp", "hmm", ""), ("pp", "se", ""),
    ("hmm", "ev", ""), ("ev", "out", ""), ("ev", "ui", "")])

draw("data_flow.png", "Data collection and preprocessing workflow", {
    "a": (1, 60, 15, 25, "API request\n(daily + hourly,\nyearly chunks)", GREY),
    "b": (19, 60, 15, 25, "Validate JSON\nand columns", CYAN),
    "c": (37, 60, 15, 25, "Hourly -> daily\nmean humidity,\npressure\n(+ valid hours)", CYAN),
    "d": (55, 60, 15, 25, "Save raw CSV\ndata/raw", GREY),
    "e": (73, 60, 15, 25, "Drop bad dates,\nduplicates; sort;\nrange checks", CYAN),
    "f": (73, 15, 25, 25, "Classify weather code\n-> Sunny/Cloudy/Rainy\n(or excluded)", BLUE),
    "g": (40, 15, 25, 25, "Save cleaned CSV\ndata/processed\n+ report JSON", GREY),
    "h": (5, 15, 25, 25, "Calendar sequence:\ngaps -> None\n(no transition counted)", NAVY),
    "x": (19, 2, 18, 8, "API down? -> import CSV", GREY),
}, [("a", "b", ""), ("b", "c", ""), ("c", "d", ""), ("d", "e", ""), ("e", "f", ""), ("f", "g", ""), ("g", "h", "")], size=(11, 4.6))

draw("hmm_architecture.png", "HMM architecture", {
    "s1": (8, 62, 16, 16, "Hidden state S(t-1)\nSunny/Cloudy/Rainy", BLUE),
    "s2": (42, 62, 16, 16, "Hidden state S(t)", BLUE),
    "s3": (76, 62, 16, 16, "Hidden state S(t+1)", BLUE),
    "o1": (8, 18, 16, 16, "Observation O(t-1)\nhumidity x pressure", CYAN),
    "o2": (42, 18, 16, 16, "Observation O(t)\n(9 symbols)", CYAN),
    "o3": (76, 18, 16, 16, "Observation O(t+1)", CYAN),
}, [("s1", "s2", "A"), ("s2", "s3", "A"), ("s1", "o1", "B"), ("s2", "o2", "B"), ("s3", "o3", "B")], size=(10, 4.2))

draw("workflow.png", "Project execution workflow", {
    "1": (1, 40, 14, 22, "1 Download\nor import CSV", GREY), "2": (18, 40, 14, 22, "2 Preprocess\n+ classify", CYAN),
    "3": (35, 40, 14, 22, "3 Fit on train\n(80%)", CYAN), "4": (52, 40, 14, 22, "4 Evaluate on\ntest (20%)", CYAN),
    "5": (69, 40, 14, 22, "5 Figures +\nreport tables", BLUE), "6": (86, 40, 13, 22, "6 Dashboard\n+ slides", NAVY),
}, [("1", "2", ""), ("2", "3", ""), ("3", "4", ""), ("4", "5", ""), ("5", "6", "")], size=(11, 2.8))

draw("use_case.png", "Application use cases", {
    "u": (2, 38, 16, 24, "User /\nStudent", GREY),
    "a": (38, 76, 30, 12, "Explore historical weather", CYAN), "b": (38, 58, 30, 12, "View Markov chain & forecast", CYAN),
    "c": (38, 40, 30, 12, "Run HMM inference (Forward/Viterbi)", CYAN), "d": (38, 22, 30, 12, "Compare seasons", CYAN),
    "e": (38, 4, 30, 12, "Inspect model evaluation", CYAN),
}, [("u", "a", ""), ("u", "b", ""), ("u", "c", ""), ("u", "d", ""), ("u", "e", "")], size=(8, 5))
print("diagrams written to", OUT)
