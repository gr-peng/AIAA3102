"""Append-only budget reconciliation; unknown usage is never invented as zero."""
import fcntl
import json
from decimal import Decimal
from pathlib import Path


def ledger_totals(rows):
    calls = {}
    for row in rows:
        key = row["call_id"]
        event = row["event"]
        if event == "request":
            if key in calls:
                raise ValueError("Duplicate request ID in ledger")
            calls[key] = {"state": "pending", "amount": Decimal(0)}
        elif event in {"usage", "failure_reservation", "reconciliation"}:
            if key not in calls:
                raise ValueError("Accounting entry has no request")
            value = row["reserved_rmb"] if event == "failure_reservation" else row["cost_rmb"]
            amount = Decimal(value)
            if not amount.is_finite() or amount < 0:
                raise ValueError("Invalid accounting amount")
            if event == "failure_reservation" and calls[key]["state"] != "pending":
                raise ValueError("Cannot reserve a resolved call twice")
            if event in {"usage", "reconciliation"} and calls[key]["state"] == "confirmed":
                raise ValueError("Duplicate confirmation for the same call")
            calls[key] = {"state": "reserved" if event == "failure_reservation" else "confirmed", "amount": amount}
    known = sum((c["amount"] for c in calls.values() if c["state"] == "confirmed"), Decimal(0))
    reserved = sum((c["amount"] for c in calls.values() if c["state"] == "reserved"), Decimal(0))
    return {"known": known, "reserved": reserved, "spent": known+reserved,
            "pending": [k for k, c in calls.items() if c["state"] == "pending"]}


def run_receipts_complete(events, ledger, run_log, config):
    """Require a matching transport receipt, local cost event and ledger charge per call."""
    from .planner import token_cost
    requests = [e["call_id"] for e in events if e["event"] == "llm_request"]
    ids = set(requests)
    if not ids or len(ids) != len(requests):
        return False
    entries = [e for e in ledger if e["event"] == "request" and e.get("run_log") == str(run_log.resolve())]
    if {e["call_id"] for e in entries} != ids or len(entries) != len(ids):
        return False
    usage = {}
    for event in events:
        if event["event"] == "llm_response":
            response = event["response"]
            if response.get("model") not in config["allowed_response_models"]:
                return False
            if event["call_id"] in usage or not isinstance(response.get("usage"), dict):
                return False
            usage[event["call_id"]] = response["usage"]
    if set(usage) != ids:
        return False
    for records, kind in [(events, "llm_usage"), (ledger, "usage")]:
        charges = [e for e in records if e["event"] == kind and e["call_id"] in ids]
        if len(charges) != len(ids) or {e["call_id"] for e in charges} != ids:
            return False
        for charge in charges:
            raw = usage[charge["call_id"]]
            if charge["usage"] != raw or Decimal(charge["cost_rmb"]) != token_cost(raw, config):
                return False
    return True


def reconcile(args):
    from .audit import ROOT, Journal, digest
    from .planner import token_cost
    receipt_path = Path(args.receipt).resolve()
    receipt = json.loads(receipt_path.read_text())
    if not receipt.get("source") or not receipt.get("reason") or not receipt.get("call_id"):
        raise ValueError("Receipt requires source, reason, call_id and actual usage")
    evidence = Path(receipt["evidence_file"])
    if not evidence.is_absolute():evidence = receipt_path.parent / evidence
    if not evidence.is_file() or evidence.stat().st_size == 0:
        raise ValueError("A nonempty service usage receipt/log file is required")
    matches = []
    for path in (ROOT / ".budget").glob("*.jsonl"):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        requests = [r for r in rows if r["event"] == "request" and r["call_id"] == receipt["call_id"]]
        if requests:matches.append((path, requests[0]))
    if len(matches) != 1:raise ValueError("Receipt must identify exactly one recorded request")
    path, request = matches[0]
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        if any(r["call_id"] == receipt["call_id"] and r["event"] in {"usage", "reconciliation"} for r in rows):
            raise ValueError("Call already has confirmed accounting")
        original = Path(request["run_log"]).parent
        config = json.loads((original / "provider.json").read_text())
        cost = token_cost(receipt["usage"], config)
        record = dict(call_id=receipt["call_id"], usage=receipt["usage"], cost_rmb=str(cost),
                      source=receipt["source"], reason=receipt["reason"], evidence_sha256=digest(evidence),
                      receipt_sha256=digest(receipt_path), evidence_path=str(evidence.resolve()))
        Journal(path).log("reconciliation", **record)
        Journal(original / "events.jsonl").log("reconciliation", **record)
        if (original / "artifact_manifest.json").exists():
            import shutil
            from .verification import seal_run
            shutil.copyfile(original / "artifact_manifest.json", original / f"artifact_manifest_before_{receipt['call_id']}.json")
            seal_run(original)
    print("Reconciliation appended; original request and reservation preserved. No model calls made.")
