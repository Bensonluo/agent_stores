"""Offline regression tests for shopping tail diagnostics."""

import json
from unittest.mock import AsyncMock

import pytest

from app.services.commerce.conversation import CommerceConversation, CommerceRouteDecision
from app.services.llm.base import LLMResponse
from app.tests.e2e.compare_shopping_speed import timing
from app.tests.e2e.live_shopping import LLMFactory, Measured, MeasuredCommerce
from app.tests.e2e.planning_latency import profile


def event(phase, ms, turn=1, **values):
    return {"phase": phase, "ms": ms, "turn": turn, **values}


def response(*calls, finish="tool_calls"):
    return LLMResponse(
        content="private response",
        model="offline",
        tool_calls=[{"id": "private-id", "name": name, "arguments": args} for name, args in calls],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        finish_reason=finish,
    )


def measured(monkeypatch):
    fake = AsyncMock()
    monkeypatch.setattr(LLMFactory, "create_from_settings", lambda: fake)
    instance = Measured()
    instance.turn = 1
    return instance


async def test_duplicate_only_within_turn_without_persisting_arguments(monkeypatch, capsys):
    llm = measured(monkeypatch)
    search = ("search", '{"colors":["private shade"], "size":1}')
    same = ("search", {"size": 1, "colors": ["private shade"]})
    batch = response(search, same, ("lookup", same[1]), ("search", {"size": 2}))
    llm.inner.generate_with_tools.side_effect = [
        batch,
        response(same, ("search", "malformed private"), finish="length"),
        response(search),
    ]
    assert await llm.generate_with_tools([], []) is batch
    await llm.generate_with_tools([], [])
    llm.timings.append(event("chat", 100))
    llm.turn = 2
    await llm.generate_with_tools([], [])
    llm.timings.append(event("chat", 20, 2))
    report = profile([{"case_id": "bundle", "timings": llm.timings}])
    assert report["repeated_tools"] == {"search": 2}
    assert report["repeated_tool_requests"] == 2
    assert report["unparsed_tool_requests"] == 1
    assert report["tool_requests"] == 7
    assert report["repeated_tool_turns"] == 1
    assert report["truncated_calls"] == 1
    assert report["slowest_turns"][1]["repeated_tool_requests"] == 0
    assert "private" not in json.dumps([report, llm.timings]) + capsys.readouterr().out
    assert timing(llm.timings)["total_tokens"] == report["total_tokens"] == 45


async def test_nonrouting_generations_have_separate_profile_but_keep_legacy_phase(monkeypatch):
    llm = measured(monkeypatch)
    llm.inner.generate.return_value = response(finish="stop")

    async def route(self):
        await self.provider.generate([])
        return CommerceRouteDecision(route="shopping", confidence=1, reason="test")

    monkeypatch.setattr(CommerceConversation, "route", route)
    conversation = MeasuredCommerce.__new__(MeasuredCommerce)
    conversation.provider = llm
    await conversation.route()
    await llm.generate([])
    llm.timings.append(event("chat", 500))
    report = profile([{"case_id": "review", "timings": llm.timings}])
    assert report["calls"] == 2
    assert report["stages"]["route"]["count"] == 1
    assert report["stages"]["auxiliary"]["count"] == 1
    assert timing(llm.timings)["calls_by_stage"] == {"route": 2}


def test_chat_totals_exclude_overlapping_spans_and_keep_multiple_turns():
    events = [
        event("funnel", 100),
        event("route", 80, prompt_tokens=10, completion_tokens=2),
        event("plan", 160, prompt_tokens=20, completion_tokens=5),
        event("store", 30),
        event("chat", 300),
        event("chat", 40, 2),
    ]
    report = profile(
        [
            {"case_id": "first", "timings": events},
            {"case": {"case_id": "second"}, "timings": [event("chat", 330)]},
        ]
    )
    assert report["count"] == 3 and report["calls"] == 2
    assert report["total_ms"] == 670 and report["p50_ms"] == 300
    assert report["p95_ms"] == report["max_ms"] == 330
    assert report["model_turn_latency"]["p50_ms"] == 300
    assert report["slowest_cases"][0]["case_id"] == "first"
    assert report["slowest_turns"][0]["case_id"] == "second"
    assert report["slowest_turns"][1]["slowest_call_ms"] == 160
    assert report["stages"]["plan"]["total_tokens"] == 25
    assert report["total_tokens"] == 37
    assert report["unknown_finish_calls"] == 2


def test_nearest_rank_p95_and_bounded_slow_cases():
    report = profile(
        [{"case_id": f"case_{n}", "timings": [event("chat", n)]} for n in range(1, 21)]
    )
    assert report["p50_ms"] == 10.5 and report["p95_ms"] == 19 and report["max_ms"] == 20
    assert len(report["slowest_cases"]) == len(report["slowest_turns"]) == 5


async def test_failed_or_partial_calls_never_count_as_zero_tokens(monkeypatch):
    llm = measured(monkeypatch)
    llm.inner.generate_with_tools.side_effect = TimeoutError("private error")
    with pytest.raises(TimeoutError):
        await llm.generate_with_tools([], [])
    llm.timings.extend(
        [
            event("plan", 10, tools=["search"], prompt_tokens=12, completion_tokens=3),
            event("chat", 100),
        ]
    )
    report = profile([{"case_id": "timeout", "timings": llm.timings}])
    assert report["calls"] == 2 and report["error_calls"] == 1
    assert report["missing_usage_calls"] == 1
    assert report["total_tokens"] is None
    assert report["untracked_tool_requests"] == 1
    assert "private" not in json.dumps([report, llm.timings])


def test_missing_timings_are_distinguished_from_fast_success():
    metrics = profile(
        [{"case_id": "scripted"}, {"case_id": "aborted", "timings": [event("plan", 18)]}]
    )
    assert metrics["p50_ms"] is metrics["p95_ms"] is metrics["max_ms"] is None
    assert metrics["cases_without_timings"] == 2
    assert metrics["unmatched_turns"] == 1
    assert metrics["total_tokens"] is None


@pytest.mark.parametrize("ms", [-1, float("inf"), float("nan"), True])
def test_invalid_times_are_rejected(ms):
    with pytest.raises(ValueError, match="duration"):
        profile([{"case_id": "invalid", "timings": [event("chat", ms)]}])


def test_duplicate_chat_times_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        profile([{"case_id": "invalid", "timings": [event("chat", 5), event("chat", 6)]}])
