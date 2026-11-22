"""Run artifact manifests and independent evidence audit."""
import json
from decimal import Decimal
from pathlib import Path

from .audit import digest, write_json
from .planner import token_cost


def seal_run(run):
    run = Path(run)
    manifest = {str(p.relative_to(run)): digest(p) for p in sorted(run.rglob("*"))
                if p.is_file() and p.name != "artifact_manifest.json" and "__pycache__" not in p.parts}
    write_json(run / "artifact_manifest.json", manifest)


def audit_run(run):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    source = json.loads((run / "source_manifest.json").read_text())
    failures = []
    for rel, expected in source.items():
        path = run / "source_snapshot" / rel
        if not path.exists() or digest(path) != expected:failures.append("source:" + rel)
    model = run / summary["final_model"]
    if not model.exists() or digest(model) != summary["model_sha256"]:failures.append("final_model")
    if (run / "artifact_manifest.json").exists():
        manifest = json.loads((run / "artifact_manifest.json").read_text())
        required = {"summary.json", "events.jsonl", "task.json", summary["final_model"]}
        if summary.get("test_evaluated"):
            required.update({"test_predictions.csv", "test_predictions.npy", "test_metrics.json",
                             "FINAL_EVALUATION_STARTED", "development_manifest.json"})
        failures.extend("unsealed:" + name for name in sorted(required - manifest.keys()))
        for rel, expected in manifest.items():
            path = run / rel
            if not path.exists() or digest(path) != expected:failures.append("artifact:" + rel)
    elif summary.get("engine") == "research_v2":
        failures.append("missing:artifact_manifest.json")
    if (run / "FINAL_EVALUATION_STARTED").exists() and not summary.get("test_evaluated"):
        failures.append("incomplete:final_evaluation")
    events = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines()]
    calls = [r for r in events if r["event"] == "llm_usage"]
    cost = Decimal(0)
    if calls:
        config = json.loads((run / "provider.json").read_text())
        for r in calls:
            expected = token_cost(r["usage"], config)
            if expected != Decimal(r["cost_rmb"]):failures.append("cost:" + r["call_id"])
            cost += expected
    result = {"artifacts_valid": not failures, "failures": failures, "confirmed_this_run_rmb": str(cost),
              "model_calls": len(calls), "test_evaluated": summary["test_evaluated"],
              "historical_reservation_rmb": summary.get("llm_unconfirmed_reserve_rmb", "0"),
              "note": "Checks consistency with recorded hashes/usage; not proof of authenticity or independent test performance."}
    return result


def audit_command(args):
    result = audit_run(args.run)
    print(json.dumps(result, indent=2))
    if not result["artifacts_valid"]:raise SystemExit(1)
