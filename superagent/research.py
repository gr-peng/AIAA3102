"""Autonomous hypothesis → experiment → diagnose → revise → confirm → refit loop."""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .audit import ROOT, Journal, digest, source_manifest, write_json
from .data import load_split, read_task
from .diagnostics import detailed_profile, paired_comparison
from .planner import APIPlanner, BudgetStop
from .runner import data_manifest, environment
from .specs import search_space, seed_specs, validate_spec


def successes(history):
    return sorted([h for h in history if h["status"] == "ok" and h["candidate"]["family"] != "dummy"],
                  key=lambda h: h["validation_accuracy"], reverse=True)


def ensemble_proposal(history, modality, n_features, *, use_error_counts=False):
    ranked = successes(history)
    if len(ranked) < 2:
        return None
    base = [h for h in ranked if h["candidate"]["family"] != "ensemble"]
    if len(base) < 2:
        return None
    anchor = base[0]
    def partner_score(other):
        direct = other.get("relative_errors", {}).get(anchor["candidate"]["id"])
        reverse = anchor.get("relative_errors", {}).get(other["candidate"]["id"])
        if direct:
            fixed, introduced = direct["fixed"], direct["introduced"]
        elif reverse:
            fixed, introduced = reverse["introduced"], reverse["fixed"]
        else:
            return (False, 0, other["validation_accuracy"])
        # Give the anchor twice the voting weight; this utility only schedules a trial.
        return (True, 2 * fixed - introduced, other["validation_accuracy"])

    if use_error_counts:
        second = max(base[1:], key=partner_score)
    else:
        primary = anchor["candidate"]
        second = next((trial for trial in base[1:]
                       if trial["candidate"]["family"] != primary["family"]
                       or trial["candidate"]["features"] != primary["features"]), base[1])
    return validate_spec({"family": "ensemble", "members": [base[0]["candidate"], second["candidate"]],
                          "weights": [2, 1], "voting": "soft"}, modality, n_features)


def reserved_ensemble(history, modality, n_features, slots):
    """In the final two slots, compare distinct partners under identical weights."""
    if slots not in (1, 2):
        return None
    baseline = ensemble_proposal(history, modality, n_features)
    if baseline is None:
        return None
    challenger = ensemble_proposal(history, modality, n_features, use_error_counts=True)
    distinct = challenger["id"] != baseline["id"]
    attempted = {trial["candidate"]["id"] for trial in history}
    if not distinct and (slots == 2 or any(h["candidate"]["family"] == "ensemble" for h in history)):
        return None
    for spec, name in [(baseline, "feature or family diversity"), (challenger, "validation error complementarity")]:
        if spec["id"] not in attempted:
            return {"action": "experiment", "spec": spec, "reason": "Reserved ensemble trial: " + name,
                    "hypothesis": "Test whether " + name + " improves measured voting accuracy"}
    return None


def fallback_proposal(info, history, seed):
    modality, n_features = info["modality"], info["shape"][1]
    tried = {h["candidate"]["id"] for h in history}
    if len(successes(history)) >= 4 and not any(h["candidate"]["family"] == "ensemble" for h in history):
        spec = ensemble_proposal(history, modality, n_features)
        if spec and spec["id"] not in tried:
            return {"action": "experiment", "spec": spec, "reason": "Test complementary models with training-fold calibration", "hypothesis": "Different error patterns may improve ensemble generalization"}
    for spec in seed_specs(modality, n_features):
        if spec["id"] not in tried:
            return {"action": "experiment", "spec": spec, "reason": "Explore a different reusable recipe", "hypothesis": "Representation or regularization can reduce validation errors"}
    ranked = successes(history)
    rng = np.random.default_rng(seed + len(history))
    for _ in range(30):
        base = next((h["candidate"] for h in ranked if h["candidate"]["family"] != "ensemble"), seed_specs(modality, n_features)[0])
        raw = json.loads(json.dumps(base));raw.pop("id", None)
        if "C" in raw["params"]:
            raw["params"]["C"] = float(10 ** rng.uniform(-2, 1.5))
            if modality == "text_pair":
                raw["features"]["nb_weight"] = bool(rng.integers(2))
        elif raw["family"] == "catboost":
            raw["params"].update(depth=int(rng.integers(4, 10)), iterations=int(rng.integers(600, 1601)), l2_leaf_reg=float(rng.uniform(2, 20)))
            raw["features"]["frequency"] = bool(rng.integers(2))
        else:
            raw["params"]["min_samples_leaf"] = int(rng.integers(1, 15))
        spec = validate_spec(raw, modality, n_features)
        if spec["id"] not in tried:
            return {"action": "experiment", "spec": spec, "reason": "Refine the current winning family within validated bounds", "hypothesis": "Adjust bias/variance using validation feedback"}
    return {"action": "stop", "reason": "No untried valid experiment found"}


def execute_trial(task, spec, folder, settings, mode, remaining):
    if folder.exists():
        # An interrupted worker's files are evidence, never silently overwritten.
        folder.rename(folder.with_name(folder.name + f"_interrupted_{time.time_ns()}"))
    folder.mkdir(parents=True)
    write_json(folder / "spec.json", spec)
    # Export a runnable factory, compiled from the validated experiment language.
    factory = ("import json\nfrom superagent.advanced_models import build_advanced\n"
               f"SPEC = json.loads({json.dumps(spec, sort_keys=True)!r})\n"
               "def make_model(X_train, modality, seed=3102, threads=4):\n"
               "    return build_advanced(SPEC, modality, X_train, seed, threads)\n")
    (folder / "candidate.py").write_text(factory)
    command = [sys.executable, "-m", "superagent", "_research_worker", "--task", str(Path(task).resolve()),
               "--spec", str((folder / "spec.json").resolve()), "--output", str(folder.resolve()), "--mode", mode,
               "--seed", str(settings["seed"]), "--threads", str(settings["threads"]), "--folds", str(settings["cv_folds"])]
    env = os.environ.copy()
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[name] = str(settings["threads"])
    if settings.get("provider"):
        env.pop(json.loads(Path(settings["provider"]).read_text())["api_key_env"], None)
    start = time.monotonic()
    with (folder / "stdout.log").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            proc.wait(timeout=max(1, min(settings["trial_seconds"], remaining)))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL);proc.wait()
            return {"status": "timeout", "error": "Experiment exceeded compute time limit", "seconds": time.monotonic()-start}
    if proc.returncode:
        error = (folder / "stderr.log").read_text()[-1800:]
        return {"status": "failed", "error": error, "seconds": time.monotonic()-start}
    result = json.loads((folder / "result.json").read_text())
    result["worker_wall_seconds"] = time.monotonic()-start
    return result


def run_research(args):
    out = Path(args.output).resolve()
    config = read_task(args.task)
    X, y = load_split(config, "train"); Xv, yv = load_split(config, "val")
    info = detailed_profile(X, y, Xv, yv, config)
    manifests = source_manifest()
    inputs = data_manifest(config)
    identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    fingerprint = {"source": manifests, "inputs": inputs, "task": digest(args.task)}
    if args.resume:
        state = json.loads((out / "checkpoint.json").read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume requires identical source, task and data")
        settings = state["settings"]
        if settings.get("provider") and digest(settings["provider"]) != state["provider_hash"]:
            raise ValueError("Provider configuration changed; refusing resume")
        if state["phase"] == "complete":
            print((out / "summary.json").read_text());return
    else:
        if not 3 <= args.max_trials <= 40 or not 2 <= args.cv_folds <= 5 or not 1 <= args.confirm_top <= 4 or args.time_budget <= 0 or args.threads < 1 or args.trial_seconds <= 0:
            raise ValueError("Invalid trial, confirmation or compute limits")
        if args.planner == "llm" and not args.provider:
            raise ValueError("LLM research requires a provider config")
        out.mkdir(parents=True, exist_ok=False)
        settings = {k: v for k, v in vars(args).items() if k not in {"func", "resume"}}
        settings["task"] = str(Path(args.task).resolve())
        if settings.get("provider"):
            settings["provider"] = str(Path(settings["provider"]).resolve())
        state = {"phase": "search", "history": [], "confirmations": [], "pending": None, "elapsed_seconds": 0,
                 "fingerprint": fingerprint, "settings": settings, "planner_halted": False,
                 "provider_hash": digest(settings["provider"]) if settings.get("provider") else None}
        for name, value in [("task.json", config), ("source_manifest.json", manifests), ("input_manifest.json", inputs),
                            ("profile.json", info), ("environment.json", environment()), ("run_options.json", settings)]:
            write_json(out / name, value)
        for rel in manifests:
            dst = out / "source_snapshot" / rel;dst.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(ROOT / rel, dst)
        if settings.get("provider"):
            shutil.copyfile(settings["provider"], out / "provider.json")
    journal = Journal(out / "events.jsonl")
    started = time.monotonic(); elapsed_before = state["elapsed_seconds"]

    def checkpoint():
        state["elapsed_seconds"] = elapsed_before + time.monotonic() - started
        write_json(out / "checkpoint.json", state)

    def remaining():
        return settings["time_budget"] - elapsed_before - (time.monotonic() - started)

    checkpoint()
    journal.log("research_resumed" if args.resume else "research_started", fingerprint=fingerprint,
                policy="Search on validation; confirm top candidates on training folds; select 75% validation + 25% CV; refit train+val")
    api = APIPlanner(json.loads(Path(settings["provider"]).read_text()), journal, identity) if settings["planner"] == "llm" else None
    modality, n_features = info["modality"], info["shape"][1]
    history = state["history"]
    if state["phase"] == "search":
        while len(history) < settings["max_trials"] and remaining() > 15:
            i = len(history)
            if state["pending"]:
                decision = state["pending"]
            elif i == 0:
                decision = {"action": "experiment", "reason": "Mandatory reference baseline", "hypothesis": "Measure majority reference accuracy",
                            "spec": validate_spec({"family": "dummy"}, modality, n_features)}
            else:
                decision = reserved_ensemble(history, modality, n_features, settings["max_trials"] - i)
                if decision is None:
                    try:
                        decision = api.propose(info, search_space(modality), history, settings["max_trials"]-i) if api else fallback_proposal(info, history, settings["seed"])
                    except BudgetStop as exc:
                        state["planner_halted"] = True;journal.log("planner_halted", reason=str(exc));checkpoint();break
                    except (ValueError, TypeError, KeyError, AttributeError) as exc:
                        journal.log("invalid_planner_response", error=str(exc))
                        decision = fallback_proposal(info, history, settings["seed"])
                if decision.get("action") == "stop" and len(successes(history)) >= 4:
                    journal.log("planner_stop", reason=decision.get("reason"));break
                try:
                    spec = validate_spec(decision.get("spec"), modality, n_features)
                    if spec["id"] in {h["candidate"]["id"] for h in history}:
                        raise ValueError("Repeated experiment")
                    decision["spec"] = spec
                except (ValueError, TypeError, KeyError) as exc:
                    journal.log("proposal_rejected", proposal=decision, error=str(exc))
                    decision = fallback_proposal(info, history, settings["seed"])
                    if decision["action"] == "stop":break
            state["pending"] = decision;checkpoint()
            journal.log("research_decision", round=i, **decision)
            folder = out / f"trial_{i:02d}"
            result = execute_trial(settings["task"], decision["spec"], folder, settings, "trial", remaining())
            result.update(candidate=decision["spec"], trial=folder.name, hypothesis=decision.get("hypothesis", decision["reason"]), reason=decision["reason"])
            ranked = successes(history)
            if result["status"] == "ok" and ranked:
                reference = np.load(out / ranked[0]["trial"] / "validation_predictions.npy")
                candidate = np.load(folder / "validation_predictions.npy")
                result["comparison"] = paired_comparison(reference, candidate, yv)
                if result["candidate"]["family"] != "ensemble":
                    result["relative_errors"] = {}
                    for other in ranked:
                        if other["candidate"]["family"] == "ensemble":
                            continue
                        previous = np.load(out / other["trial"] / "validation_predictions.npy")
                        counts = paired_comparison(previous, candidate, yv)
                        result["relative_errors"][other["candidate"]["id"]] = {
                            "fixed": counts["fixed_errors"], "introduced": counts["new_errors"]}

            history.append(result);state["pending"] = None
            journal.log("experiment_finished", **result)
            write_json(out / "experiments.json", history);checkpoint()
            print(f"research {i}: {result['candidate']['family']} {result['status']} accuracy={result.get('validation_accuracy')}", flush=True)
        state["phase"] = "confirm";checkpoint()
    ranked = successes(history) or [h for h in history if h["status"] == "ok"]
    if not ranked:
        raise RuntimeError("No successful experiments; inspect worker errors")
    if state["phase"] == "confirm":
        for h in ranked[:settings["confirm_top"]]:
            if h["candidate"]["id"] in {r["candidate"]["id"] for r in state["confirmations"]}:
                continue
            if remaining() < 10:break
            folder = out / ("confirmation_" + h["candidate"]["id"])
            result = execute_trial(settings["task"], h["candidate"], folder, settings, "cv", remaining())
            result.update(candidate=h["candidate"], validation_accuracy=h["validation_accuracy"], trial=h["trial"])
            if result["status"] == "ok":result["selection_score"] = .75*h["validation_accuracy"] + .25*result["cv_mean"]
            state["confirmations"].append(result);journal.log("confirmation_finished", **result);checkpoint()
        confirmed = [r for r in state["confirmations"] if r["status"] == "ok"]
        selected = max(confirmed, key=lambda r: (r["selection_score"], r["validation_accuracy"])) if confirmed else ranked[0]
        state["selected"] = selected;state["phase"] = "refit";checkpoint()
        journal.log("model_selected", selection=selected, confirmation_available=bool(confirmed))
    selected = state["selected"]
    if state["phase"] == "refit":
        solution = out / "solution"
        if remaining() > 5:
            refit = execute_trial(settings["task"], selected["candidate"], solution, settings, "refit", remaining())
        else:
            solution.mkdir(exist_ok=True);refit = {"status": "skipped", "reason": "Wall-clock budget exhausted"}
        if refit["status"] != "ok":
            shutil.copyfile(out / selected["trial"] / "model.joblib", solution / "model.joblib")
        journal.log("refit_finished", **refit)
        if source_manifest() != manifests or data_manifest(config) != inputs or digest(args.task) != fingerprint["task"]:
            raise RuntimeError("Source/task/data changed during autonomous run")
        unresolved = bool(api and (api.unconfirmed_reserve or state["planner_halted"]))
        current_receipts = False
        if api:
            from .accounting import run_receipts_complete, ledger_totals
            ledger = [json.loads(line) for line in api.ledger.path.read_text().splitlines()]
            events = [json.loads(line) for line in journal.path.read_text().splitlines()]
            totals = ledger_totals(ledger)
            current_receipts = run_receipts_complete(events, ledger, journal.path, api.config)
            eligible = current_receipts and not state["planner_halted"] and not totals["pending"] and totals["spent"] <= 20
        else:
            eligible = False
        summary = {"engine": "research_v2", "status": "accounting_unresolved" if unresolved else "development_complete",
            "planner": settings["planner"], "selected_candidate": selected["candidate"],
            "validation_accuracy": selected["validation_accuracy"], "confirmation_cv_mean": selected.get("cv_mean"),
            "selection_score": selected.get("selection_score"), "selection_rule": "0.75 validation + 0.25 training CV among confirmed finalists; validation fallback if none confirmed",
            "validation_model": selected["trial"] + "/model.joblib", "final_model": "solution/model.joblib",
            "refit_train_plus_val": refit["status"] == "ok", "model_sha256": digest(solution / "model.joblib"),
            "task_snapshot_sha256": digest(out / "task.json"), "test_evaluated": False,
            "llm_cost_rmb_cumulative": str(api.spent) if api else "0", "llm_confirmed_cost_rmb": str(api.known_spent) if api else "0",
            "llm_unconfirmed_reserve_rmb": str(api.unconfirmed_reserve) if api else "0", "llm_accounting_complete": not unresolved,
            "planner_halted": state["planner_halted"], "current_run_receipts_complete": current_receipts,
            "eligible_for_final_evaluation": eligible,
            "experiments": len(history), "elapsed_seconds": elapsed_before + time.monotonic()-started}
        write_json(out / "summary.json", summary);write_json(out / "selected_spec.json", selected["candidate"])
        state["phase"] = "complete";checkpoint();journal.log("research_completed", **summary)
    from .reporting import render_report
    render_report(out)
    from .verification import seal_run
    seal_run(out)
    print((out / "summary.json").read_text())
