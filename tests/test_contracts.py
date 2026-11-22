import json
from decimal import Decimal

import joblib
import numpy as np
import pytest

from superagent.data import load_split, profile
from superagent.models import PairDifference, build, catalog
from superagent.planner import APIPlanner, BudgetStop, offline_choose, token_cost, validate_provider


def provider():
    return {"family": "DeepSeek", "model": "test-model", "resolved_model": "test-version",
            "release_date": "2026-10-01", "release_source": "https://example.org/release",
            "pricing_as_of": "2026-10-21", "pricing_source": "https://example.org/price",
            "verified": True, "api_key_env": "UNIT_TEST_KEY", "base_url": "https://example.org",
            "input_rmb_per_million": 2, "output_rmb_per_million": 8,
            "context_limit_tokens": 32768, "max_output_tokens": 100,
            "allowed_response_models": ["test-model"]}


def test_test_split_is_inaccessible_before_final_phase():
    with pytest.raises(ValueError, match="final evaluation"):
        load_split({}, "test")


def test_cached_input_is_charged_at_standard_price():
    usage = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
             "prompt_cache_hit_tokens": 900}
    assert token_cost(usage, provider()) == Decimal("0.0036")
    with pytest.raises(ValueError):
        token_cost({**usage, "total_tokens": 200}, provider())


@pytest.mark.parametrize("change", [{"family": "Other"}, {"release_date": "2026-10-22"},
    {"verified": False}, {"input_rmb_per_million": 0}, {"output_rmb_per_million": "NaN"}])
def test_ineligible_provider_is_rejected(change):
    with pytest.raises(ValueError):
        validate_provider({**provider(), **change})


def test_pair_features_swap_sign_and_pipeline_reloads(tmp_path):
    X = np.array([["wonderful bright news today", "sad dark news today"],
                  ["sad dark news today", "wonderful bright news today"]] * 4)
    y = np.array([1, 0] * 4)
    transformer = PairDifference().fit(X)
    assert np.allclose(transformer.transform(X).toarray(), -transformer.transform(X[:, ::-1]).toarray())
    model = build({"family": "logistic", "C": 1, "vectorizer": "word"}, "text_pair", X, 3102, 1).fit(X, y)
    joblib.dump(model, tmp_path / "model.joblib")
    restored = joblib.load(tmp_path / "model.joblib")
    assert np.array_equal(model.predict(X), restored.predict(X))
    assert np.array_equal(restored.predict(X), 1 - restored.predict(X[:, ::-1]))


def test_unknown_categories_and_missing_values():
    X = np.array([[1, "red"], [2, None], [3, "blue"], [4, "red"]] * 5, dtype=object)
    y = np.array([0, 0, 1, 1] * 5)
    model = build({"family": "logistic", "C": 1}, "tabular", X, 3102, 1).fit(X, y)
    assert model.predict(np.array([[None, "unseen"], [3, None]], dtype=object)).shape == (2,)


def test_feedback_changes_next_experiment_without_task_name():
    options = catalog("tabular")
    base = [{"candidate": options[0], "status": "ok", "validation_accuracy": 0.5}]
    assert offline_choose({"modality": "tabular"}, options, base)["candidate_id"] == "cat_d6"
    history = base + [{"candidate": options[2], "status": "ok", "validation_accuracy": 0.8},
                      {"candidate": options[4], "status": "ok", "validation_accuracy": 0.7}]
    first = offline_choose({"modality": "tabular"}, options, history)
    history[1]["validation_accuracy"] = 0.6
    second = offline_choose({"modality": "tabular"}, options, history)
    assert first["candidate_id"] != second["candidate_id"]


def test_multiclass_text_and_image_adapters():
    X = np.array([["red apple fruit"], ["blue boat water"], ["green tree forest"]] * 3)
    y = np.array([0, 1, 2] * 3)
    model = build({"family": "logistic", "C": 1, "vectorizer": "word"}, "text", X, 1, 1).fit(X, y)
    assert set(model.predict(X)) == {0, 1, 2}
    images = np.random.default_rng(1).normal(size=(12, 8, 8, 3))
    labels = np.arange(12) % 3
    assert profile(images, labels, {})["modality"] == "image"
    model = build({"family": "logistic", "C": 1}, "image", images, 1, 1).fit(images, labels)
    assert model.predict(images).shape == (12,)


def test_provider_records_usage_and_enforces_budget(tmp_path, monkeypatch):
    import superagent.planner as p
    from superagent.audit import Journal
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setenv("UNIT_TEST_KEY", "not-a-real-key")
    calls = []
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return {"model": "test-model", "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
                    "choices": [{"message": {"content": '{"candidate_id":"a","reason":"test"}'}}]}
    monkeypatch.setattr(p.requests, "post", lambda *a, **kw: calls.append(kw) or Response())
    planner = APIPlanner(provider(), Journal(tmp_path / "events.jsonl"), "task")
    assert planner.choose({}, [], [])["candidate_id"] == "a"
    assert planner.spent == Decimal("0.0036")
    assert "not-a-real-key" not in (tmp_path / "events.jsonl").read_text()
    planner.spent = Decimal("19.999")
    with pytest.raises(BudgetStop):
        planner.choose({}, [], [])
    assert len(calls) == 1


def test_unknown_usage_blocks_future_runs(tmp_path, monkeypatch):
    import superagent.planner as p
    from superagent.audit import Journal
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setenv("UNIT_TEST_KEY", "not-a-real-key")
    (tmp_path / ".budget").mkdir()
    Journal(tmp_path / ".budget/task.jsonl").log("request", call_id="unresolved")
    with pytest.raises(BudgetStop, match="unknown usage"):
        APIPlanner(provider(), Journal(tmp_path / "events.jsonl"), "task")


def test_failure_reservation_is_not_claimed_as_actual_token_cost(tmp_path, monkeypatch):
    import superagent.planner as p
    from superagent.audit import Journal
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setenv("UNIT_TEST_KEY", "not-a-real-key")
    (tmp_path / ".budget").mkdir()
    ledger = Journal(tmp_path / ".budget/task.jsonl")
    ledger.log("request", call_id="unresolved", reserved_rmb="2.1")
    ledger.log("failure_reservation", call_id="unresolved", reserved_rmb="2.1", actual_tokens=None)
    planner = APIPlanner(provider(), Journal(tmp_path / "events.jsonl"), "task")
    assert planner.spent == Decimal("2.1")
    assert planner.known_spent == Decimal("0")
    assert planner.unconfirmed_reserve == Decimal("2.1")
