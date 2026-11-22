import fcntl
import json
from pathlib import Path

import pytest

from scripts.reserve_interrupted import reserve
from superagent.accounting import ledger_totals


def setup_pending(tmp_path):
    run=tmp_path/'runs'/'unfinished';run.mkdir(parents=True)
    events=run/'events.jsonl'
    events.write_text(json.dumps({'event':'llm_request','call_id':'interrupted'})+'\n')
    budget=tmp_path/'.budget';budget.mkdir()
    ledger=budget/'task.jsonl'
    ledger.write_text(json.dumps({'event':'request','call_id':'interrupted','reserved_rmb':'2.129920','run_log':str(events)})+'\n')
    return run,ledger


def test_interruption_reservation_preserves_unknown_usage_and_is_one_shot(tmp_path):
    run,ledger=setup_pending(tmp_path)
    reserve(run,'Test process terminated',root=tmp_path)
    rows=[json.loads(line) for line in ledger.read_text().splitlines()]
    total=ledger_totals(rows)
    assert total['known']==0
    assert str(total['reserved'])=='2.129920'
    assert total['pending']==[]
    assert rows[-1]['actual_usage']=='unknown'
    with pytest.raises(ValueError,match='exactly one'):
        reserve(run,'Do not duplicate',root=tmp_path)


def test_cannot_reserve_live_request_or_ignore_existing_response(tmp_path):
    run,ledger=setup_pending(tmp_path)
    with ledger.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            reserve(run,'Live process',root=tmp_path)
    with (run/'events.jsonl').open('a') as events:
        events.write(json.dumps({'event':'llm_response','call_id':'interrupted'})+'\n')
    with pytest.raises(ValueError,match='response exists'):
        reserve(run,'Existing response',root=tmp_path)
    assert ledger_totals([json.loads(line) for line in ledger.read_text().splitlines()])['pending']==['interrupted']
