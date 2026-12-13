"""Run pipeline stages: python -m src.pipeline [preprocess|evaluate|seasonal|all]"""
import json
import sys

from src.config import PROJECT_ROOT, RESULTS_DIR
from src.figures import generate_all
from src.report_assets import build as build_report_assets
from src.results_summary import build as build_summary
from src.evaluation import evaluate_models, save_results
from src.preprocessing import clean_weather_data, load_processed, load_raw, save_processed
from src.seasonal_analysis import compare_seasons


def run_preprocess():
    df, report = clean_weather_data(load_raw())
    save_processed(df)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "preprocessing_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


def run_evaluate():
    results = evaluate_models(load_processed())
    save_results(results)
    print(f"Train: {results['train_period']}  Test: {results['test_period']}")
    print(results["table"].round(4).to_string(index=False))


def run_seasonal():
    comp = compare_seasons(load_processed())
    for line in comp["summary"]:
        print(line)


def run_figures():
    paths = generate_all(load_processed())
    print(f"Saved {len(paths)} figures to {paths[0].parent}")


def run_report_assets():
    names = build_report_assets(load_processed(), PROJECT_ROOT / "docs" / "report" / "generated")
    print("Wrote LaTeX tables/macros:", ", ".join(names))


def run_summary():
    print("Wrote", build_summary(load_processed()))


def run_presentation():
    import runpy
    runpy.run_path(str(PROJECT_ROOT / "scripts" / "build_presentation.py"), run_name="__main__")


STAGES = {"preprocess": [run_preprocess], "evaluate": [run_evaluate], "seasonal": [run_seasonal],
          "figures": [run_figures], "report": [run_report_assets], "summary": [run_summary], "presentation": [run_presentation],
          "all": [run_preprocess, run_evaluate, run_seasonal, run_figures, run_report_assets, run_summary, run_presentation]}

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage not in STAGES:
        sys.exit(f"Usage: python -m src.pipeline [{'|'.join(STAGES)}]")
    try:
        for step in STAGES[stage]:
            step()
    except FileNotFoundError as exc:
        sys.exit(f"Setup needed: {exc}")
