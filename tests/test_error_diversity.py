import pytest

from superagent.research import ensemble_proposal, reserved_ensemble
from superagent.specs import validate_spec


@pytest.mark.parametrize("anchor_was_first", [True, False])
def test_member_selection_uses_oriented_validation_errors(anchor_was_first):
    models = [validate_spec({"family": "svm", "params": {"C": c}}, "text", 1)
              for c in (.1, .5, 1)]
    trials = [{"candidate": spec, "status": "ok", "validation_accuracy": score,
               "relative_errors": {}} for spec, score in zip(models, (.80, .79, .78))]
    anchor, near, diverse = models
    for i, (fixed, introduced) in enumerate([(1, 2), (8, 10)], start=1):
        if anchor_was_first:
            trials[i]["relative_errors"][anchor["id"]] = dict(fixed=fixed, introduced=introduced)
        else:
            trials[0]["relative_errors"][models[i]["id"]] = dict(fixed=introduced, introduced=fixed)
    spec = ensemble_proposal(trials, "text", 1, use_error_counts=True)
    assert [m["id"] for m in spec["members"]] == [anchor["id"], diverse["id"]]

    assert reserved_ensemble(trials, "text", 1, 3) is None
    baseline = reserved_ensemble(trials, "text", 1, 2)["spec"]
    assert [m["id"] for m in baseline["members"]] == [anchor["id"], near["id"]]
    trials.append({"candidate": baseline, "status": "ok", "validation_accuracy": .81})
    assert reserved_ensemble(trials, "text", 1, 1)["spec"] == spec
    trials.append({"candidate": spec, "status": "ok", "validation_accuracy": .79})
    assert reserved_ensemble(trials, "text", 1, 1) is None
