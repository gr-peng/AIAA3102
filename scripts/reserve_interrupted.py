"""Conservatively reserve an abandoned call's recorded upper bound; never assert usage."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from superagent.accounting import ledger_totals
from superagent.audit import Journal


def reserve(run, reason, root=ROOT):
    if not reason.strip():
        raise ValueError('An interruption reason is required')
    run = run.resolve()
    if (run / 'summary.json').exists() or (run / 'artifact_manifest.json').exists():
        raise ValueError('This command only handles interrupted, unfinished runs')
    events_path = run / 'events.jsonl'
    matches = []
    for ledger in (root / '.budget').glob('*.jsonl'):
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        pending = ledger_totals(rows)['pending']
        for row in rows:
            if row['event']=='request' and row['call_id'] in pending and Path(row['run_log']).resolve()==events_path:
                matches.append((ledger,row))
    if len(matches)!=1:
        raise ValueError('Expected exactly one abandoned pending request for this run')
    ledger, request = matches[0]
    with ledger.with_suffix('.lock').open('a') as lock:
        # The planner holds this lock throughout execution. Never reserve a live call.
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        if request['call_id'] not in ledger_totals(rows)['pending']:
            raise ValueError('Request was resolved concurrently')
        events = [json.loads(line) for line in events_path.read_text().splitlines()]
        if any(e.get('call_id')==request['call_id'] and e['event'] in {'llm_response','llm_usage'} for e in events):
            raise ValueError('A response exists; recover its actual usage instead of reserving')
        record = dict(call_id=request['call_id'],reserved_rmb=request['reserved_rmb'],
                      reason=reason,actual_usage='unknown',
                      method='Original request upper bound; planner process lock verified free')
        Journal(ledger).log('failure_reservation',**record)
        Journal(events_path).log('interrupted_request_reservation',**record)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--reason',required=True)
    args=parser.parse_args()
    print(json.dumps(reserve(args.run,args.reason),indent=2))
