import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

from .audit import ROOT, Journal, digest, source_manifest, write_json
from .data import load_split, profile, read_task, split_paths
from .models import build, catalog
from .planner import APIPlanner, BudgetStop, offline_choose


def environment():
    return {"python": sys.version, "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ["numpy", "scipy", "pandas", "scikit-learn", "joblib", "requests", "catboost"]}}


def data_manifest(config):
    # In particular, do not hash or open test files during development.
    return {split: [digest(p) for p in split_paths(config, split)] for split in ["train", "val"]}


def metrics(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def worker(args):
    config = read_task(args.task)
    spec = json.loads(Path(args.spec).read_text())
    X, y = load_split(config, "train")
    modality = profile(X, y, config)["modality"]
    Xv, yv = load_split(config, "val")
    if not set(np.unique(yv)).issubset(set(np.unique(y))):
        raise ValueError("Validation contains classes absent from training")
    if args.refit:
        X, y = np.concatenate([X, Xv]), np.concatenate([y, yv])
    model = build(spec, modality, X, args.seed, args.threads)
    start = time.monotonic()
    model.fit(X, y)
    output = Path(args.output)
    output.mkdir(exist_ok=True)
    joblib.dump(model, output / "model.joblib", compress=3)
    result = {"candidate": spec, "status": "ok", "seconds": time.monotonic() - start}
    if not args.refit:
        pred = model.predict(Xv)
        np.save(output / "validation_predictions.npy", pred)
        result.update(validation_accuracy=float(accuracy_score(yv, pred)),
                      validation_metrics=metrics(yv, pred),
                      train_accuracy=float(accuracy_score(y, model.predict(X))))
    write_json(output / "result.json", result)


def execute_worker(task, spec_path, output, args, refit=False):
    output.mkdir()
    command = [sys.executable, "-m", "superagent", "_worker", "--task", str(Path(task).resolve()),
               "--spec", str(spec_path.resolve()), "--output", str(output.resolve()),
               "--seed", str(args.seed), "--threads", str(args.threads)]
    if refit:
        command.append("--refit")
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[key] = str(args.threads)
    # Candidate workers never need access to provider credentials.
    if getattr(args, "provider", None):
        secret_name = json.loads(Path(args.provider).read_text()).get("api_key_env")
        if secret_name:
            env.pop(secret_name, None)
    try:
        with (output / "stdout.log").open("w") as out, (output / "stderr.log").open("w") as err:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err,
                                    timeout=args.trial_seconds, check=False)
        if result.returncode:
            return {"status": "failed", "exit_code": result.returncode,
                    "error": (output / "stderr.log").read_text()[-2000:]}
        return json.loads((output / "result.json").read_text())
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "seconds": args.trial_seconds}


def run(args):
    if args.max_trials < 2 or args.max_trials > 30 or args.threads < 1 or args.trial_seconds <= 0:
        raise ValueError("Use 2–30 trials and positive threads/time limits")
    if args.evaluate and args.planner != "llm":
        raise ValueError("Offline development runs cannot access the designated test set")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    journal = Journal(out / "events.jsonl")
    try:
        config = read_task(args.task)
        task_file_hash = digest(args.task)
        X, y = load_split(config, "train")
        info = profile(X, y, config)
        manifest = source_manifest()
        inputs = data_manifest(config)
        identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        write_json(out / "task.json", config)
        write_json(out / "source_manifest.json", manifest)
        write_json(out / "environment.json", environment())
        write_json(out / "input_manifest.json", inputs)
        write_json(out / "profile.json", info)
        options = {k: v for k, v in vars(args).items() if k != "func"}
        write_json(out / "run_options.json", options)
        candidates = catalog(info["modality"])
        write_json(out / "catalog.json", candidates)
        api = None
        if args.planner == "llm":
            if not args.provider:
                raise ValueError("--provider is required for LLM runs")
            provider = json.loads(Path(args.provider).read_text())
            write_json(out / "provider.json", provider)
            api = APIPlanner(provider, journal, identity)
        journal.log("run_started", planner=args.planner, profile=info, input_hashes=inputs,
                    source=manifest, test_access=False)
        history, best = [], None
        planner_halted = False
        for i in range(args.max_trials):
            if i == 0:
                decision = {"candidate_id": "majority", "reason": "Mandatory majority reference baseline"}
            else:
                remaining = [c for c in candidates if c["id"] not in {h["candidate"]["id"] for h in history}]
                try:
                    decision = api.choose(info, remaining, history) if api else offline_choose(info, candidates, history)
                except BudgetStop as exc:
                    journal.log("planner_halted", reason=str(exc))
                    planner_halted = True
                    break
                except (ValueError, KeyError, TypeError) as exc:
                    journal.log("invalid_planner_response", error=str(exc))
                    # A deterministic recovery step is explicit in the audit log.
                    decision = offline_choose(info, candidates, history)
                    decision["reason"] = "Recovery after malformed planner response. " + decision["reason"]
            journal.log("decision", round=i, **decision)
            if decision["candidate_id"] == "STOP":
                if sum(h["status"] == "ok" and h["candidate"]["family"] != "dummy" for h in history) >= 2:
                    break
                decision = offline_choose(info, candidates, history)
                journal.log("premature_stop_recovery", **decision)
            tried = {h["candidate"]["id"] for h in history}
            spec = next((c for c in candidates if c["id"] == decision["candidate_id"] and c["id"] not in tried), None)
            if spec is None:
                decision = offline_choose(info, candidates, history)
                journal.log("invalid_candidate_recovery", **decision)
                spec = next((c for c in candidates if c["id"] == decision["candidate_id"]), None)
                if spec is None:
                    break
            spec_path = out / f"spec_{i:02d}.json"
            write_json(spec_path, spec)
            trial = out / f"trial_{i:02d}"
            journal.log("experiment_started", round=i, candidate=spec)
            result = execute_worker(args.task, spec_path, trial, args)
            result["candidate"] = spec
            result["trial"] = trial.name
            history.append(result)
            journal.log("experiment_finished", **result)
            print(f"{trial.name}: {spec['id']} {result['status']} accuracy={result.get('validation_accuracy')}", flush=True)
            if result["status"] == "ok" and (best is None or result["validation_accuracy"] > best["validation_accuracy"]):
                best = result
            write_json(out / "experiments.json", history)
        if best is None:
            raise RuntimeError("No successful candidate")
        journal.log("model_selected", criterion="highest validation accuracy; first candidate wins ties",
                    candidate=best["candidate"], validation_accuracy=best["validation_accuracy"])
        selected_spec = out / "selected_spec.json"
        write_json(selected_spec, best["candidate"])
        final_dir = out / "solution"
        refit = execute_worker(args.task, selected_spec, final_dir, args, refit=True)
        if refit["status"] != "ok":
            journal.log("refit_failed", **refit)
            # Preserve a valid train-only solution if the final refit fails.
            import shutil
            shutil.copyfile(out / best["trial"] / "model.joblib", final_dir / "model.joblib")
        current_manifest = source_manifest()
        if current_manifest != manifest or data_manifest(config) != inputs or digest(args.task) != task_file_hash:
            raise RuntimeError("Source or development data changed during autonomous execution")
        pending_accounting = bool(api and (planner_halted or api.unconfirmed_reserve))
        summary = {"status": "development_complete" if args.planner == "offline" else
                   ("accounting_unresolved" if pending_accounting else "awaiting_final_evaluation"),
                   "planner": args.planner, "selected_candidate": best["candidate"],
                   "validation_accuracy": best["validation_accuracy"],
                   "validation_model": best["trial"] + "/model.joblib",
                   "final_model": "solution/model.joblib", "refit_train_plus_val": refit["status"] == "ok",
                   "model_sha256": digest(final_dir / "model.joblib"), "test_evaluated": False,
                   "task_snapshot_sha256": digest(out / "task.json"),
                   "llm_cost_rmb_cumulative": str(api.spent) if api else "0",
                   "llm_confirmed_cost_rmb": str(api.known_spent) if api else "0",
                   "llm_unconfirmed_reserve_rmb": str(api.unconfirmed_reserve) if api else "0",
                   "llm_accounting_complete": not pending_accounting,
                   "planner_halted": planner_halted, "eligible_for_final_evaluation": args.planner == "llm" and not pending_accounting}
        write_json(out / "summary.json", summary)
        journal.log("solution_saved", **summary)
        if args.evaluate:
            evaluate(out)
        print(json.dumps(summary, indent=2))
    except Exception as exc:
        journal.log("run_failed", error=str(exc), traceback=traceback.format_exc())
        raise


def evaluate(run_dir):
    """One-shot final evaluation after source and model are frozen."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    if not summary["eligible_for_final_evaluation"]:
        raise ValueError("This run is development-only or has unresolved model accounting")
    if source_manifest() != json.loads((run_dir / "source_manifest.json").read_text()):
        raise ValueError("Source changed: rerun autonomously with the submitted version")
    model_path = run_dir / summary["final_model"]
    if digest(model_path) != summary["model_sha256"]:
        raise ValueError("Selected model changed after the autonomous run")
    if digest(run_dir / "task.json") != summary["task_snapshot_sha256"]:
        raise ValueError("Task definition changed after the autonomous run")
    config = json.loads((run_dir / "task.json").read_text())
    if data_manifest(config) != json.loads((run_dir / "input_manifest.json").read_text()):
        raise ValueError("Training/validation files changed")
    research_run = summary.get("engine") == "research_v2"
    if research_run:
        from .verification import audit_run, seal_run
        from .reporting import render_report
        audit = audit_run(run_dir)
        if not audit["artifacts_valid"]:
            raise ValueError(f"Pre-evaluation audit failed: {audit['failures']}")
    # Exclusive marker prevents accidental repeated evaluation in this run.
    with (run_dir / "FINAL_EVALUATION_STARTED").open("x") as f:
        f.write(summary["model_sha256"] + "\n")
    journal = Journal(run_dir / "events.jsonl")
    if research_run:
        import shutil
        shutil.copyfile(run_dir / "artifact_manifest.json", run_dir / "development_manifest.json")
    journal.log("final_evaluation_started", model_sha256=summary["model_sha256"])
    X, y = load_split(config, "test", final_evaluation=True)
    from .research_worker import save_predictions
    pred = np.asarray(joblib.load(model_path).predict(X)).reshape(-1)
    save_predictions(run_dir / "test_predictions.npy", pred)
    import pandas as pd
    pd.DataFrame({"row_index": np.arange(len(pred)), "prediction": pred}).to_csv(run_dir / "test_predictions.csv", index=False)
    result = metrics(y, pred)
    result["test_hashes"] = [digest(p) for p in split_paths(config, "test")]
    write_json(run_dir / "test_metrics.json", result)
    summary.update(status="final_evaluated", test_evaluated=True, test_accuracy=result["accuracy"])
    write_json(run_dir / "summary.json", summary)
    journal.log("final_evaluation_finished", **result)
    if research_run:
        render_report(run_dir)
        seal_run(run_dir)


def predict(args):
    import pandas as pd
    model = joblib.load(args.model)
    if args.format == "csv":
        if not args.features:
            raise ValueError("CSV prediction requires --features in training order")
        X = pd.read_csv(args.input, usecols=args.features)[args.features].to_numpy()
    else:
        X = np.load(args.input, allow_pickle=args.allow_pickle)
    pred = np.asarray(model.predict(X)).reshape(-1)
    pd.DataFrame({"row_index": np.arange(len(pred)), "prediction": pred}).to_csv(args.output, index=False)


def main():
    parser = argparse.ArgumentParser(description="General Algorithm SuperAgent")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit", help="Verify saved source/model/artifact hashes and recompute token costs")
    p.add_argument("--run", required=True)
    from .verification import audit_command
    p.set_defaults(func=audit_command)
    p = sub.add_parser("reconcile", help="Append accounting from an actual service usage receipt")
    p.add_argument("--receipt", required=True)
    from .accounting import reconcile
    p.set_defaults(func=reconcile)
    p = sub.add_parser("research", help="Synthesize experiments, diagnose errors, confirm finalists and refit")
    p.add_argument("--task", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--planner", choices=["offline", "llm"], default="offline")
    p.add_argument("--provider")
    p.add_argument("--max-trials", type=int, default=12)
    p.add_argument("--trial-seconds", type=int, default=300)
    p.add_argument("--time-budget", type=int, default=1800)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=3102)
    p.add_argument("--confirm-top", type=int, default=2)
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    from .research import run_research
    p.set_defaults(func=run_research)
    p = sub.add_parser("_research_worker")
    for name in ["task", "spec", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--mode", choices=["trial", "cv", "refit"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--folds", type=int, default=3)
    from .research_worker import execute
    p.set_defaults(func=execute)
    p = sub.add_parser("run")
    p.add_argument("--task", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--planner", choices=["offline", "llm"], default="offline")
    p.add_argument("--provider")
    p.add_argument("--max-trials", type=int, default=7)
    p.add_argument("--trial-seconds", type=int, default=300)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=3102)
    p.add_argument("--evaluate", action="store_true")
    p.set_defaults(func=run)
    p = sub.add_parser("evaluate")
    p.add_argument("--run", required=True)
    p.set_defaults(func=lambda a: evaluate(a.run))
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--format", choices=["csv", "npy"], required=True)
    p.add_argument("--features", nargs="+")
    p.add_argument("--allow-pickle", action="store_true")
    p.add_argument("--output", required=True)
    p.set_defaults(func=predict)
    p = sub.add_parser("_worker")
    for name in ["task", "spec", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--refit", action="store_true")
    p.set_defaults(func=worker)

    p = sub.add_parser("solve", help="SuperAgent v2.0 autonomous code-gen, tree-search, and ensembling")
    p.add_argument("--task-dir")
    p.add_argument("--task")
    p.add_argument("--output", required=True)
    p.add_argument("--provider")
    p.add_argument("--metric")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--draft-count", type=int, default=4)
    p.add_argument("--max-trials", type=int, default=12)
    p.add_argument("--ensemble-trials", type=int, default=2)
    p.add_argument("--max-debug-retries", type=int, default=3)
    p.add_argument("--trial-seconds", type=int, default=600)
    p.add_argument("--time-budget", type=int, default=3600)
    p.add_argument("--budget-limit", default="20")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=3102)
    from .v2_search import run_solve
    p.set_defaults(func=run_solve)

    p = sub.add_parser("evaluate-v2", help="One-shot evaluation of SuperAgent v2.0 packaged solution")
    p.add_argument("--run", required=True)
    p.add_argument("--task-dir")
    p.add_argument("--task")
    p.add_argument("--threads", type=int, default=4)
    from .v2_search import evaluate_v2
    p.set_defaults(func=evaluate_v2)

    p = sub.add_parser("predict-v2", help="Standalone prediction with SuperAgent v2.0 packaged solution")
    p.add_argument("--run", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--threads", type=int, default=4)
    from .v2_search import predict_v2
    p.set_defaults(func=predict_v2)

    p = sub.add_parser("audit-v2", help="Audit hashes and official RMB costs for a SuperAgent v2.0 run")
    p.add_argument("--run", required=True)
    from .v2_report import audit_v2_command
    p.set_defaults(func=audit_v2_command)

    args = parser.parse_args()
    args.func(args)
