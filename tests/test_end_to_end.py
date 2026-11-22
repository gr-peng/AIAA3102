import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from superagent.audit import ROOT


def test_autonomous_run_needs_no_test_file(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 5, 5))
    y = (X.mean((1, 2)) > 0).astype(int)
    for name, ix in [("train", slice(0, 45)), ("val", slice(45, 60))]:
        np.save(tmp_path / f"X_{name}.npy", X[ix])
        np.save(tmp_path / f"y_{name}.npy", y[ix])
    task = {"format": "npy", "modality": "auto", "metric": "accuracy", "splits": {
        name: {"features": f"X_{name}.npy", "labels": f"y_{name}.npy"} for name in ["train", "val", "test"]}}
    (tmp_path / "task.json").write_text(json.dumps(task))
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, "-m", "superagent", "run", "--task", str(tmp_path / "task.json"),
        "--output", str(out), "--max-trials", "3", "--threads", "1"], cwd=ROOT,
        capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "development_complete"
    assert summary["test_evaluated"] is False
    assert summary["refit_train_plus_val"] is True
    assert (out / "solution/model.joblib").exists()
    r = subprocess.run([sys.executable, "-m", "superagent", "evaluate", "--run", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0
    assert not (out / "FINAL_EVALUATION_STARTED").exists()
