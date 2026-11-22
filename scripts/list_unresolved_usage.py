"""Print outstanding task-ledger calls as CSV for a service-side usage lookup."""
import csv
from datetime import datetime
import fcntl
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from superagent.accounting import ledger_totals


def unresolved(rows):
    ledger_totals(rows)  # Validate the append-only history before using its last state.
    requests = {}
    for row in rows:
        key = row["call_id"]
        if row["event"] == "request":
            requests[key] = (row, "pending")
        elif row["event"] == "failure_reservation":
            requests[key] = (requests[key][0], "reserved")
        elif row["event"] in {"usage", "reconciliation"}:
            requests.pop(key, None)
    for key, (request, state) in requests.items():
        local_time = datetime.fromisoformat(request["time"]).astimezone(ZoneInfo("Asia/Shanghai"))
        yield [local_time.isoformat(), Path(request["run_log"]).parent.name, key, state,
               request["reserved_rmb"]]


def main():
    records = []
    for path in sorted((ROOT / ".budget").glob("*.jsonl")):
        # Running planners hold the matching exclusive lock until completion.
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("A planner is active. Repeat after its run finishes.")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            records.extend(unresolved(rows))
    writer = csv.writer(sys.stdout)
    writer.writerow(["request_time_shanghai", "run", "local_call_id", "state", "original_upper_bound_rmb"])
    writer.writerows(sorted(records))


if __name__ == "__main__":
    main()
