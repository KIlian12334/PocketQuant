import json
import math
import threading
import time

import agent_orchestrator


def _candidate(key, *, trades=12, drawdown=-8.0, oos_return=6.0, sharpe=0.8):
    return {
        "key": key,
        "title": key.upper(),
        "development": {"metrics": {"total_return_pct": oos_return + 1.0}},
        "out_of_sample": {"metrics": {
            "total_trades": trades,
            "max_drawdown_pct": drawdown,
            "total_return_pct": oos_return,
            "sharpe": sharpe,
            "equity_volatility_pct": 9.0,
        }},
    }


def test_capped_weights_sum_to_one_hundred_and_respect_cap():
    weights = agent_orchestrator.capped_weights(
        {"a": 100.0, "b": 2.0, "c": 1.0},
        cap=0.50,
    )

    assert sum(weights.values()) == 100.0
    assert max(weights.values()) <= 50.0


def test_candidate_gate_rejects_thin_out_of_sample_result():
    evaluated = agent_orchestrator.evaluate_candidate(
        _candidate("thin", trades=2)
    )

    assert evaluated["passed"] is False
    assert "fewer than 3 out-of-sample trades" in evaluated["rejection_reasons"]


def test_candidate_gate_rejects_and_sanitises_non_finite_metrics():
    candidate = _candidate("invalid")
    candidate["development"]["metrics"]["total_return_pct"] = None
    candidate["out_of_sample"]["metrics"].update({
        "total_trades": float("nan"),
        "max_drawdown_pct": None,
        "total_return_pct": float("inf"),
        "sharpe": float("-inf"),
        "equity_volatility_pct": float("nan"),
    })

    evaluated = agent_orchestrator.evaluate_candidate(candidate)

    assert evaluated["passed"] is False
    assert math.isfinite(evaluated["score"])
    assert "missing or non-finite development return" in evaluated["rejection_reasons"]
    assert any("missing or non-finite out-of-sample metrics" in reason for reason in evaluated["rejection_reasons"])
    assert all(
        math.isfinite(float(value))
        for value in evaluated["out_of_sample"]["metrics"].values()
    )


def test_btc_only_fallback_and_normalised_plans_do_not_add_eth():
    mixed_plan = agent_orchestrator._fallback_portfolio_plan(
        "Build a complete crypto momentum portfolio"
    )

    fallback = agent_orchestrator._fallback_portfolio_plan(
        "Build a complete BTC momentum portfolio"
    )
    normalised = agent_orchestrator._normalise_plan(
        mixed_plan,
        "Build a complete Bitcoin momentum portfolio",
    )

    for plan in (fallback, normalised):
        encoded = json.dumps(plan).upper()
        assert "ETH-USD" not in encoded
        assert all(item["asset"] == "BTC-USD" for item in plan["candidates"])
        assert len(plan["research"]) == agent_orchestrator.RESEARCH_COUNT
        assert len(plan["candidates"]) == agent_orchestrator.CANDIDATE_COUNT


def test_eth_only_fallback_does_not_add_btc():
    plan = agent_orchestrator._fallback_portfolio_plan(
        "Build an Ethereum momentum portfolio"
    )

    assert "BTC-USD" not in json.dumps(plan).upper()
    assert all(item["asset"] == "ETH-USD" for item in plan["candidates"])


def test_execute_pipeline_runs_all_tasks_and_passes_research_evidence():
    plan = {
        "research": [
            {"key": "r1", "title": "R1", "question": "Q1"},
            {"key": "r2", "title": "R2", "question": "Q2"},
        ],
        "candidates": [
            {
                "key": "c1", "title": "C1", "asset": "BTC-USD",
                "interval": "4h", "objective": "O1", "research_keys": ["r1", "r2"],
            },
            {
                "key": "c2", "title": "C2", "asset": "ETH-USD",
                "interval": "4h", "objective": "O2", "research_keys": ["r1"],
            },
        ],
        "portfolio": {"maximum_strategies": 2},
    }
    evidence_seen = {}

    def research_runner(spec):
        if spec["key"] == "r2":
            raise RuntimeError("missing sample")
        return {"answer": "measured evidence"}

    def candidate_runner(spec, evidence):
        evidence_seen[spec["key"]] = [item["key"] for item in evidence]
        return _candidate(spec["key"])

    def portfolio_builder(selected, ranked):
        return {
            "metrics": {
                "total_return_pct": 4.0,
                "max_drawdown_pct": -5.0,
                "total_trades": 24,
            },
            "allocations": {item["key"]: 50.0 for item in selected},
        }

    run = agent_orchestrator.execute_pipeline(
        plan,
        research_runner=research_runner,
        candidate_runner=candidate_runner,
        portfolio_builder=portfolio_builder,
    )

    assert run["status"] == "complete"
    assert evidence_seen == {"c1": ["r1"], "c2": ["r1"]}
    assert len(run["candidates"]) == 2
    assert len(run["portfolio"]["selected"]) == 2
    assert "2 research studies" not in run["report"]
    assert "1 research study" in run["report"]
    assert "4 chronological simulations" in run["report"]


def test_execute_pipeline_builds_exploratory_paper_portfolio_when_all_candidates_fail_gates():
    plan = {
        "research": [],
        "candidates": [{
            "key": "thin", "title": "Thin", "asset": "BTC-USD",
            "interval": "1h", "objective": "O", "research_keys": [],
        }],
        "portfolio": {"maximum_strategies": 3},
    }
    called = False

    def portfolio_builder(selected, ranked):
        nonlocal called
        called = True
        assert selected[0]["passed"] is False
        return {
            "metrics": {
                "total_return_pct": float("nan"),
                "max_drawdown_pct": None,
                "total_trades": float("inf"),
            },
            "allocations": {"thin": float("nan")},
        }

    run = agent_orchestrator.execute_pipeline(
        plan,
        research_runner=lambda spec: {},
        candidate_runner=lambda spec, evidence: _candidate("thin", trades=1),
        portfolio_builder=portfolio_builder,
    )

    assert called is True
    assert run["status"] == "complete"
    assert run["portfolio"]["status"] == "ready"
    assert run["portfolio"]["exploratory"] is True
    assert run["portfolio"]["paper_only"] is True
    assert run["portfolio"]["validation_passed"] is False
    assert [item["key"] for item in run["portfolio"]["selected"]] == ["thin"]
    assert run["portfolio"]["allocations"] == {"thin": 100.0}
    assert all(
        math.isfinite(float(value))
        for value in run["portfolio"]["metrics"].values()
    )
    assert "exploratory paper-only portfolio" in run["report"]
    assert "nan" not in run["report"].lower()
    assert "inf" not in run["report"].lower()


def test_execute_pipeline_stays_not_ready_when_no_candidate_backtest_completes():
    plan = {
        "research": [],
        "candidates": [{
            "key": "broken", "title": "Broken", "asset": "BTC-USD",
            "interval": "1h", "objective": "O", "research_keys": [],
        }],
        "portfolio": {"maximum_strategies": 3},
    }
    called = False

    def portfolio_builder(selected, ranked):
        nonlocal called
        called = True
        return {}

    run = agent_orchestrator.execute_pipeline(
        plan,
        research_runner=lambda spec: {},
        candidate_runner=lambda spec, evidence: (_ for _ in ()).throw(RuntimeError("failed")),
        portfolio_builder=portfolio_builder,
    )

    assert called is False
    assert run["status"] == "partial"
    assert run["portfolio"]["status"] == "not_ready"
    assert "No completed candidate" in run["report"]


def test_timed_out_research_is_failed_and_downstream_candidates_continue():
    plan = {
        "research": [
            {"key": "hung", "title": "Hung research", "question": "Q1"},
            {"key": "usable", "title": "Usable research", "question": "Q2"},
        ],
        "candidates": [{
            "key": "candidate", "title": "Candidate", "asset": "BTC-USD",
            "interval": "1h", "objective": "O", "research_keys": ["hung", "usable"],
        }],
        "portfolio": {"maximum_strategies": 1},
    }
    release_hung_runner = threading.Event()
    evidence_seen = []

    def research_runner(spec):
        if spec["key"] == "hung":
            try:
                release_hung_runner.wait(2.0)
            except Exception:
                return {"answer": "a broad runner exception handler swallowed the deadline"}
        return {"answer": spec["key"]}

    def candidate_runner(spec, evidence):
        evidence_seen.extend(item["key"] for item in evidence)
        return _candidate(spec["key"])

    started = time.monotonic()
    try:
        run = agent_orchestrator.execute_pipeline(
            plan,
            research_runner=research_runner,
            candidate_runner=candidate_runner,
            portfolio_builder=lambda selected, ranked: {
                "metrics": {"total_return_pct": 1, "max_drawdown_pct": -1, "total_trades": 12},
            },
            task_timeout_seconds=0.05,
        )
    finally:
        release_hung_runner.set()

    assert time.monotonic() - started < 1.0
    assert run["research"][0]["status"] == "failed"
    assert run["research"][0]["timed_out"] is True
    assert "exceeded its 0.05s timeout" in run["research"][0]["error"]
    assert run["research"][1]["status"] == "succeeded"
    assert evidence_seen == ["usable"]
    assert run["candidates"][0]["status"] == "succeeded"
    assert run["portfolio"]["status"] == "ready"


def test_resume_reuses_successes_and_retries_stale_running_tasks():
    plan = {
        "research": [
            {"key": "r1", "title": "R1", "question": "Q1"},
            {"key": "r2", "title": "R2", "question": "Q2"},
        ],
        "candidates": [
            {
                "key": "c1", "title": "C1", "asset": "BTC-USD",
                "interval": "1h", "objective": "O1", "research_keys": ["r1"],
            },
            {
                "key": "c2", "title": "C2", "asset": "BTC-USD",
                "interval": "4h", "objective": "O2", "research_keys": ["r1", "r2"],
            },
        ],
        "portfolio": {"maximum_strategies": 2},
    }
    completed_candidate = {**_candidate("c1"), "status": "succeeded"}
    resume_from = {
        "status": "running",
        "plan": plan,
        "events": [{"stage": "research", "key": "r2", "status": "running", "message": "old"}],
        "research": [
            {"key": "r1", "title": "R1", "status": "succeeded", "answer": "saved"},
            {"key": "r2", "title": "R2", "status": "running"},
        ],
        "candidates": [
            completed_candidate,
            {"key": "c2", "title": "C2", "status": "running"},
        ],
        "portfolio": {},
    }
    calls = {"research": [], "candidate": [], "portfolio": 0}
    checkpoints = []

    def research_runner(spec):
        calls["research"].append(spec["key"])
        return {"answer": "fresh"}

    def candidate_runner(spec, evidence):
        calls["candidate"].append(spec["key"])
        assert [item["key"] for item in evidence] == ["r1", "r2"]
        return _candidate(spec["key"])

    def portfolio_builder(selected, ranked):
        calls["portfolio"] += 1
        return {
            "metrics": {"total_return_pct": 2, "max_drawdown_pct": -2, "total_trades": 24},
        }

    run = agent_orchestrator.execute_pipeline(
        plan,
        research_runner=research_runner,
        candidate_runner=candidate_runner,
        portfolio_builder=portfolio_builder,
        resume_from=resume_from,
        on_checkpoint=lambda state: checkpoints.append(state),
    )

    assert calls == {"research": ["r2"], "candidate": ["c2"], "portfolio": 1}
    assert run["status"] == "complete"
    assert any(event["status"] == "resumed" for event in run["events"])
    assert checkpoints[-1]["status"] == "complete"
    assert [item["status"] for item in run["research"]] == ["succeeded", "succeeded"]
    assert [item["status"] for item in run["candidates"]] == ["succeeded", "succeeded"]


def test_resume_of_ready_run_is_idempotent():
    plan = {
        "research": [],
        "candidates": [{
            "key": "c1", "title": "C1", "asset": "BTC-USD",
            "interval": "1h", "objective": "O", "research_keys": [],
        }],
        "portfolio": {"maximum_strategies": 1},
    }
    completed_candidate = {
        **_candidate("c1"),
        "status": "succeeded",
    }
    resume_from = {
        "status": "complete",
        "plan": plan,
        "research": [],
        "candidates": [completed_candidate],
        "portfolio": {
            "status": "ready",
            "selected_keys": ["c1"],
            "metrics": {"total_return_pct": 2, "max_drawdown_pct": -2, "total_trades": 12},
            "allocations": {"c1": 100},
            "exploratory": False,
        },
        "report": "Saved completion report.",
    }

    def must_not_run(*_args):
        raise AssertionError("completed work was executed again")

    run = agent_orchestrator.execute_pipeline(
        plan,
        research_runner=must_not_run,
        candidate_runner=must_not_run,
        portfolio_builder=must_not_run,
        resume_from=resume_from,
    )

    assert run["status"] == "complete"
    assert run["portfolio"]["status"] == "ready"
    assert run["portfolio"]["allocations"] == {"c1": 100.0}
    assert run["report"] == "Saved completion report."
