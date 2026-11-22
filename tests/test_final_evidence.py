"""Exercise the final CLI against synthetic data and a local planner double."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from superagent import planner
from superagent.audit import ROOT
from superagent.runner import main
from superagent.verification import audit_run


def test_final_evaluation_preserves_evidence(tmp_path, monkeypatch):
    # Only the planning transport is replaced. The workers and final evaluation are real.
    monkeypatch.setattr(planner, "ROOT", tmp_path)
    monkeypatch.setenv("SUPERAGENT_API_KEY", "fixture")
    provider = json.loads((ROOT / "configs/provider.research.json").read_text())
    payload = {"action": "experiment", "reason": "Measure text feature performance",
               "spec": {"family": "svm"}}
    class Reply:
        def raise_for_status(self):
            pass
        def json(self):
            return {"model": provider["model"], "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    "choices": [{"message": {"content": json.dumps(payload)}}]}

    monkeypatch.setattr(planner.requests, "post", lambda *args, **kwargs: Reply())
    for split, n in [("train", 36), ("val", 12), ("test", 10)]:
        labels = ["tea", "coffee"] * (n // 2)
        pd.DataFrame({"text": [f"{label} drink {row}" for row, label in enumerate(labels)],
                      "label": labels}).to_csv(tmp_path / f"{split}.csv", index=False)
    task = tmp_path / "contract.json"
    task.write_text(json.dumps({"format": "csv", "modality": "text", "metric": "accuracy",
                                "features": ["text"], "target": "label",
                                "splits": {s: {"file": f"{s}.csv"} for s in ("train", "val", "test")}}))
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["superagent", "research", "--task", str(task), "--output",
                        str(out), "--planner", "llm", "--provider", str(ROOT / "configs/provider.research.json"),
                        "--max-trials", "3", "--confirm-top", "1", "--threads", "1"])
    main()
    def evaluate():
        return subprocess.run([sys.executable, "-m", "superagent", "evaluate", "--run", str(out)],
                              cwd=ROOT, capture_output=True, text=True, timeout=30)
    manifest = out / "artifact_manifest.json"
    original = manifest.read_bytes()
    manifest.unlink()
    assert not audit_run(out)["artifacts_valid"]
    assert evaluate().returncode != 0
    assert not (out / "FINAL_EVALUATION_STARTED").exists()
    manifest.write_bytes(original)
    result = evaluate()
    assert result.returncode == 0, result.stderr
    assert (out / "development_manifest.json").read_bytes() == original
    assert audit_run(out)["artifacts_valid"]
    csv = pd.read_csv(out / "test_predictions.csv")
    assert np.array_equal(csv.prediction, np.load(out / "test_predictions.npy", allow_pickle=False))
    accuracy = (csv.prediction == pd.read_csv(tmp_path / "test.csv").label).mean()
    assert json.loads((out / "test_metrics.json").read_text())["accuracy"] == accuracy
    for name in ("research_report.html", "research_report.md"):
        assert f"Final designated-test accuracy: {accuracy:.4%}" in (out / name).read_text()
    assert evaluate().returncode != 0
    (out / "test_predictions.csv").write_text("modified")
    assert "artifact:test_predictions.csv" in audit_run(out)["failures"]


def test_accounting_distinguishes_development_reserves_from_missing_final_receipts():
    from pathlib import Path
    from superagent.accounting import run_receipts_complete
    usage = {"prompt_tokens": 10, "completion_tokens": 10}
    log = Path("/fixture/current/events.jsonl")
    config = dict(allowed_response_models=["unit"], input_rmb_per_million=2, output_rmb_per_million=8)
    charge = dict(call_id="current", usage=usage, cost_rmb="0.0001")
    ledger = [dict(event="request", call_id="old", run_log="/fixture/old/events.jsonl"),
              dict(event="failure_reservation", call_id="old", reserved_rmb="2.1"),
              dict(event="request", call_id="current", run_log=str(log)), dict(event="usage", **charge)]
    events = [dict(event="llm_request", call_id="current"),
              dict(event="llm_response", call_id="current", response=dict(model="unit", usage=usage)),
              dict(event="llm_usage", **charge)]
    assert run_receipts_complete(events, ledger, log, config)
    assert not run_receipts_complete(events[:-1], ledger, log, config)
    assert not run_receipts_complete(events, ledger[:-1], log, config)
    assert not run_receipts_complete(events, ledger + [ledger[-1]], log, config)


def test_pair_fold_keys_ignore_orientation_only_for_preference_tasks():
    from superagent.diagnostics import fold_group_keys
    X = np.array([["A", "B"], ["B", "A"], ["A", "C"]])
    a, b, c = fold_group_keys(X, "text_pair")
    assert a == b and a != c
    a, b, _ = fold_group_keys(X, "tabular")
    assert a != b
