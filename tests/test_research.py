import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.base import clone

from superagent.advanced_models import TableRecipe, PreferenceRecipe, PreferenceNB, VisionRecipe, build_advanced
from superagent.audit import ROOT
from superagent.diagnostics import paired_comparison, detailed_profile
from superagent.specs import validate_spec, signature


@pytest.mark.parametrize("raw", [
    {"family": "catboost", "params": {"depth": 1000}},
    {"family": "catboost", "params": {"iterations": True}},
    {"family": "catboost", "code": "import os"},
    {"family": "logistic", "params": {"C": float("nan")}},
    {"family": "logistic", "features": {"interactions": [[0, 4]]}},
    {"family": "logistic", "features": {"frequency": "yes"}},
    {"family": "logistic", "members": []},
])
def test_spec_rejects_invalid_or_executable_inputs(raw):
    with pytest.raises(ValueError):
        validate_spec(raw, "tabular", 3)


def test_semantically_identical_plans_have_identical_ids():
    a = validate_spec({"family": "logistic", "features": {"interactions": [[2, 0], [0, 2]]}}, "tabular", 3)
    b = validate_spec({"family": "logistic", "params": {"C": 1}, "features": {"interactions": [[0, 2]]}}, "tabular", 3)
    assert a == b and a["id"] == signature(a)


def test_frequency_and_interactions_are_fitted_only_on_training():
    spec = validate_spec({"family": "catboost", "features": {"frequency": True, "interactions": [[0, 1]]}}, "tabular", 2)
    X = np.array([[1, "a"], [2, "a"], [3, "b"]], dtype=object)
    recipe = TableRecipe(spec["features"]).fit(X)
    output = recipe.transform(np.array([[4, "a"], [5, "unseen"]], dtype=object))
    assert output["freq_f1"].tolist() == [2/3, 0]
    assert "cross_0_1" in output
    assert recipe.frequencies_["f1"] == {"a": 2/3, "b": 1/3}


def test_supervised_preference_features_preserve_swap_symmetry_and_clone(tmp_path):
    X = np.array([["bright optimistic message", "dark pessimistic message"],
                  ["dark pessimistic message", "bright optimistic message"]] * 6)
    y = np.tile([1, 0], 6)
    spec = validate_spec({"family": "logistic", "features": {"nb_weight": True}}, "text_pair", 2)
    model = build_advanced(spec, "text_pair", X, 1, 1).fit(X, y)
    assert np.array_equal(model.predict(X), 1-model.predict(X[:, ::-1]))
    assert not hasattr(clone(model).named_steps["log_count_ratio"], "ratio_")
    joblib.dump(model, tmp_path / "m.joblib")
    assert np.array_equal(joblib.load(tmp_path / "m.joblib").predict(X), model.predict(X))


def test_soft_ensemble_calibrates_svm_on_training_and_preserves_classes():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(60, 4));y = np.arange(60) % 3
    members = [{"family": "logistic"}, {"family": "svm"}]
    spec = validate_spec({"family": "ensemble", "members": members, "weights": [2, 1]}, "tabular", 4)
    model = build_advanced(spec, "tabular", X, 3, 1).fit(X, y)
    assert np.array_equal(model.classes_, [0, 1, 2])
    assert np.allclose(model.predict_proba(X).sum(1), 1)
    assert model.estimators_[1].__class__.__name__ == "CalibratedClassifierCV"


def test_catboost_recipe_accepts_mixed_numeric_missing_and_unknown():
    X = np.array([[1, "a"], [2, "b"], [None, "c"], [4, None]] * 5, dtype=object)
    y = np.tile([0, 1, 0, 1], 5)
    spec = validate_spec({"family": "catboost", "params": {"iterations": 100}, "features": {"frequency": True}}, "tabular", 2)
    model = build_advanced(spec, "tabular", X, 3, 1).fit(X, y)
    assert model.predict(np.array([[None, "unseen"], [5, "a"]], dtype=object)).shape == (2,)


def test_vision_features_support_both_channel_orders():
    X = np.random.default_rng(5).uniform(size=(5, 12, 16, 3))
    features = validate_spec({"family": "svm"}, "image")["features"]
    a = VisionRecipe(features).fit_transform(X)
    b = VisionRecipe(features).fit_transform(X.transpose(0, 3, 1, 2))
    assert np.allclose(a, b) and np.isfinite(a).all()


def test_profile_and_error_comparison_have_no_dataset_identity():
    X = np.array([["a", 1], ["b", 2], ["c", 3], ["a", 1]], dtype=object)
    p = detailed_profile(X, np.array([0, 1, 1, 0]), X[:2], np.array([0, 1]), {"modality": "tabular"})
    assert p["training_duplicate_fraction"] == .25 and p["validation_overlap_fraction"] == 1
    assert "training_mutual_information" in p["columns"][0]
    result = paired_comparison(np.array([0, 1, 0]), np.array([1, 1, 0]), np.array([1, 1, 1]))
    assert result["fixed_errors"] == 1 and result["new_errors"] == 0


def test_profile_handles_all_missing_constant_and_partly_missing_columns():
    X = np.array([[None, 1, "a"], [None, 1, None]] * 10, dtype=object)
    y = np.tile([0, 1], 10)
    detail = detailed_profile(X, y, X[:4], y[:4], {"modality": "tabular"})
    json.dumps(detail, allow_nan=False)
    assert detail["columns"][0]["missing_fraction"] == 1


def test_research_end_to_end_confirmation_resume_and_source_factory(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 6, 6)); y = (X.mean((1, 2)) > 0).astype(int)
    for name, ix in [("train", slice(0, 44)), ("val", slice(44, 60))]:
        np.save(tmp_path / f"X_{name}.npy", X[ix]);np.save(tmp_path / f"y_{name}.npy", y[ix])
    task = {"format": "npy", "modality": "auto", "metric": "accuracy", "splits": {
        n: {"features": f"X_{n}.npy", "labels": f"y_{n}.npy"} for n in ["train", "val", "test"]}}
    (tmp_path / "task.json").write_text(json.dumps(task))
    out = tmp_path / "run"
    command = [sys.executable, "-m", "superagent", "research", "--task", str(tmp_path / "task.json"), "--output", str(out),
               "--max-trials", "3", "--cv-folds", "2", "--confirm-top", "1", "--threads", "1"]
    r = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout+r.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["confirmation_cv_mean"] is not None and summary["refit_train_plus_val"]
    assert not summary["test_evaluated"]
    assert (out / "research_report.html").exists() and (out / "source_snapshot/superagent/research.py").exists()
    from superagent.verification import audit_run
    assert audit_run(out)["artifacts_valid"]
    spec = importlib.util.spec_from_file_location("exported_candidate", out / "trial_01/candidate.py")
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.make_model(X[:44], "image", threads=1).fit(X[:44], y[:44]).predict(X[44:]).shape == (16,)
    before = (out / "events.jsonl").read_bytes()
    r = subprocess.run(command + ["--resume"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and (out / "events.jsonl").read_bytes() == before
    # Simulate a crash after a proposal was checkpointed but before trial completion
    # was committed. Existing worker files must be preserved and the spec reused.
    checkpoint = json.loads((out / "checkpoint.json").read_text())
    original_second = checkpoint["history"][1]["candidate"]
    checkpoint.update(phase="search", history=checkpoint["history"][:1], confirmations=[],
                      pending={"action": "experiment", "spec": original_second,
                               "reason": "Persisted decision before simulated interruption", "hypothesis": "Resume exact spec"})
    (out / "checkpoint.json").write_text(json.dumps(checkpoint))
    r = subprocess.run(command + ["--resume"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout+r.stderr
    resumed = json.loads((out / "checkpoint.json").read_text())
    assert resumed["phase"] == "complete" and resumed["history"][1]["candidate"] == original_second
    assert list(out.glob("trial_01_interrupted_*"))
    assert audit_run(out)["artifacts_valid"]
    checkpoint = json.loads((out / "checkpoint.json").read_text());checkpoint["fingerprint"]["task"] = "tampered"
    (out / "checkpoint.json").write_text(json.dumps(checkpoint))
    r = subprocess.run(command + ["--resume"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "identical source" in r.stderr
    assert not audit_run(out)["artifacts_valid"]


def test_ledger_reconciliation_replaces_reserve_without_losing_evidence():
    from decimal import Decimal
    from superagent.accounting import ledger_totals
    rows = [{"event": "request", "call_id": "a"},
            {"event": "failure_reservation", "call_id": "a", "reserved_rmb": "2.1"}]
    assert ledger_totals(rows)["reserved"] == Decimal("2.1")
    rows.append({"event": "reconciliation", "call_id": "a", "cost_rmb": "0.001"})
    total = ledger_totals(rows)
    assert total["reserved"] == 0 and total["known"] == Decimal("0.001") and not total["pending"]
    with pytest.raises(ValueError, match="Duplicate confirmation"):
        ledger_totals(rows + [{"event": "usage", "call_id": "a", "cost_rmb": "1"}])


def test_confirmation_uses_grouped_training_data_without_loading_validation(tmp_path):
    from types import SimpleNamespace
    from superagent.research_worker import execute
    X = np.repeat(np.random.default_rng(8).normal(size=(20, 5, 5)), 2, axis=0)
    y = np.repeat(np.arange(20) % 2, 2)
    np.save(tmp_path / "X.npy", X);np.save(tmp_path / "y.npy", y)
    task = {"format": "npy", "metric": "accuracy", "splits": {
        "train": {"features": "X.npy", "labels": "y.npy"},
        "val": {"features": "DOES_NOT_EXIST.npy", "labels": "DOES_NOT_EXIST.npy"}}}
    (tmp_path / "task.json").write_text(json.dumps(task))
    spec = validate_spec({"family": "svm"}, "image")
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "cv";out.mkdir()
    execute(SimpleNamespace(task=tmp_path / "task.json", spec=tmp_path / "spec.json", output=out,
                            mode="cv", folds=3, seed=1, threads=1))
    result = json.loads((out / "result.json").read_text())
    assert result["method"] == "stratified_group_kfold_exact_feature_rows" and len(result["fold_scores"]) == 3
    assert np.load(out / "oof_predictions.npy").shape == (40,)


def test_reconciliation_requires_receipt_and_preserves_prior_records(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import superagent.audit as audit
    from superagent.accounting import reconcile, ledger_totals
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    ledger = tmp_path / ".budget";ledger.mkdir()
    run = tmp_path / "run";run.mkdir()
    (run / "provider.json").write_text(json.dumps({"input_rmb_per_million": 2, "output_rmb_per_million": 8}))
    path = ledger / "task.jsonl"
    audit.Journal(path).log("request", call_id="test-call", run_log=str(run / "events.jsonl"), reserved_rmb="2.1")
    audit.Journal(path).log("failure_reservation", call_id="test-call", reserved_rmb="2.1")
    receipt = {"call_id": "test-call", "usage": {"prompt_tokens": 100, "completion_tokens": 20},
               "source": "synthetic unit-test evidence", "reason": "test only", "evidence_file": "service-record.txt"}
    receipt_path = tmp_path / "receipt.json";receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="nonempty"):
        reconcile(SimpleNamespace(receipt=receipt_path))
    (tmp_path / "service-record.txt").write_text("Synthetic unit-test record; no real service call.")
    reconcile(SimpleNamespace(receipt=receipt_path))
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert [r["event"] for r in rows] == ["request", "failure_reservation", "reconciliation"]
    assert ledger_totals(rows)["reserved"] == 0
    assert str(ledger_totals(rows)["known"]) == "0.00036"
    with pytest.raises(ValueError, match="already"):
        reconcile(SimpleNamespace(receipt=receipt_path))


def test_generic_multiclass_text_csv_complete_pipeline_with_string_labels(tmp_path):
    import pandas as pd
    topics = ['painting sculpture gallery', 'laboratory physics chemistry', 'football stadium tournament']
    labels = ['arts', 'science', 'sport']
    for split, count, offset in [('train', 90, 0), ('val', 30, 100)]:
        rows = [{'text': f'This sample article discusses {topics[i % 3]} and related community events number {i+offset}',
                 'label': labels[i % 3]} for i in range(count)]
        pd.DataFrame(rows).to_csv(tmp_path / f'{split}.csv', index=False)
    task = {'format':'csv','modality':'auto','metric':'accuracy','features':['text'],'target':'label',
            'splits':{s:{'file':f'{s}.csv'} for s in ['train','val','test']}}
    (tmp_path/'task.json').write_text(json.dumps(task))
    out=tmp_path/'run'
    command=[sys.executable,'-m','superagent','research','--task',str(tmp_path/'task.json'),
             '--output',str(out),'--max-trials','3','--confirm-top','1','--cv-folds','3','--threads','1']
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    summary=json.loads((out/'summary.json').read_text())
    assert summary['confirmation_cv_mean'] is not None and summary['refit_train_plus_val']
    assert json.loads((out/'profile.json').read_text())['modality']=='text'
    model=joblib.load(out/'solution/model.joblib')
    predictions=model.predict(pd.read_csv(tmp_path/'val.csv')[['text']].to_numpy())
    assert set(predictions)==set(labels)
    assert not summary['test_evaluated'] and not (tmp_path/'test.csv').exists()
