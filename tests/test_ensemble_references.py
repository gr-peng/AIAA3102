from decimal import Decimal

import pytest

from superagent.planner import APIPlanner
from superagent.specs import validate_spec, search_space


def test_planner_expands_only_successful_base_ids(monkeypatch):
    planner = APIPlanner.__new__(APIPlanner)
    planner.spent = Decimal(0)
    a, b, failed = [validate_spec({"family": "svm", "params": {"C": c}}, "image", 8)
                    for c in (0.1, 1, 5)]
    ids = [a["id"], b["id"]]
    history = [{"status": status, "candidate": spec, "validation_accuracy": score}
               for spec, status, score in [(a, "ok", .9), (b, "ok", .8), (failed, "failed", 0)]]
    spec = {"family": "ensemble", "member_ids": ids, "weights": [2, 1]}

    def reply(system, payload):
        assert payload["successful_base_ids"] == [a["id"], b["id"]]
        return {"action": "experiment", "spec": spec, "reason": "Compare complementary errors"}

    monkeypatch.setattr(planner, "_request", reply)
    def propose():
        return planner.propose({"modality": "image"}, search_space("image"), history, 2)["spec"]

    expected = {"family": "ensemble", "members": [a, b], "weights": [2, 1]}
    assert validate_spec(propose(), "image", 8) == validate_spec(expected, "image", 8)
    for bad_ids in ([a["id"], failed["id"]], [a["id"], a["id"]], [a["id"]]):
        spec["member_ids"] = bad_ids
        with pytest.raises(ValueError):
            propose()
    spec = expected
    assert propose() == expected
