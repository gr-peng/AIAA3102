"""Replay a recorded research decision and run the frozen headline model on new text."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headline-a", default="A library opens its doors after sunset")
    parser.add_argument("--headline-b", default="What happens when a library stays open all night?")
    args = parser.parse_args()
    titles = [args.headline_a.strip(), args.headline_b.strip()]
    if not all(titles):
        parser.error("Both headline texts must contain words.")
    tasks = json.loads((ROOT / "release/freeze.json").read_text())["tasks"]
    coupons = ROOT / tasks["coupons"]
    history = json.loads((coupons / "experiments.json").read_text())
    print("RECORDED EXPERIMENT  /  coupon acceptance")
    for row in history[1:5]:
        print(f"{row['trial']}  {row['candidate']['family']:<14}  validation {row['validation_accuracy']:.2%}")
    print("Planner's recorded reason for trial_04:", history[4]["reason"])
    print("Evidence:", coupons.relative_to(ROOT) / "research_report.html")
    print("\nLIVE PREDICTION  /  headline preference")
    for name, title in zip(("A", "B"), titles):
        print(f"{name}  {title}")
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "example.csv", Path(tmp) / "prediction.csv"
        fields = ["headline_A", "headline_B"]
        with source.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([fields, titles])
        subprocess.run([sys.executable, "-m", "superagent", "predict", "--model",
                        str(ROOT / tasks["headlines"] / "solution/model.joblib"), "--format", "csv",
                        "--features", *fields, "--input", str(source), "--output", str(target)],
                       cwd=ROOT, check=True)
        with target.open(newline="") as stream:
            label = next(csv.DictReader(stream))["prediction"]
    winner = {"1": "A", "0": "B"}[label]
    print(f"Predicted higher CTR: headline {winner} (label {label}).")
    print("These example titles have no observed click-through labels.")


if __name__ == "__main__":
    main()
