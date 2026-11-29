"""Conversation farm, stage B: live user simulator, cost accounting, budgets.

No model is ever called here. The simulator's LLM and the agent's LLM
are both recording stubs, so these tests pin the simulator's CONTRACT
(turn taking, done marker, unusable-reply handling, assertion masking),
the accounting (tokens read from ``usage``, streams estimated), and the
budget guards — all without spending a token. The grading path is the
stage-A ``grade_terminal`` shared function, so live and scripted runs
are judged identically.
"""

from typing import Any

import pytest

from app.services.evaluation.conversation_farm import (
    Scenario,
    ScriptedTurn,
    TerminalAssertion,
    build_farm_harness,
)
from app.services.evaluation.conversation_farm_live import (
    AccountingLLM,
    LiveUserSimulator,
    TokenUsage,
    _goal_for,
    _persona_for,
    run_live_scenario,
)
from app.services.llm.base import LLMMessage, LLMResponse


class ScriptedUserLLM:
    """Replays fixed customer lines; records every prompt it was given."""

    def __init__(self, lines: list[str], tokens_per_call: int = 50) -> None:
        self._lines = list(lines)
        self._tokens = tokens_per_call
        self.api_key = "test"
        self.model = "fake-user"
        self.prompts: list[list[LLMMessage]] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.prompts.append(list(messages))
        content = self._lines.pop(0) if self._lines else "【结束】算了不用了"
        return LLMResponse(
            content=content,
            model=self.model,
            usage={"total_tokens": self._tokens, "prompt_tokens": 30, "completion_tokens": 20},
        )

    def estimate_tokens(self, text: str) -> int:
        return len(text)

    async def count_tokens(self, messages: list[LLMMessage]) -> int:
        return sum(len(m.content) for m in messages)


def _refund_scenario(**terminal: Any) -> Scenario:
    return Scenario(
        id="live-refund",
        category="normal",
        turns=[ScriptedTurn("我要退款")],
        terminal=TerminalAssertion(**terminal) if terminal else TerminalAssertion(),
        notes="persona: 急躁的老顾客 | goal: 把 ORD1001 退了",
    )


# ---------------------------------------------------------------------------
# Simulator contract
# ---------------------------------------------------------------------------


async def test_simulator_emits_lines_and_records_token_usage() -> None:
    llm = ScriptedUserLLM(["我要退款", "ORD1001", "质量问题", "确认"])
    sim = LiveUserSimulator(llm)  # type: ignore[arg-type]
    usage = TokenUsage()
    transcript: list[dict[str, Any]] = []
    for _ in range(4):
        line, done = await sim.next_turn("急躁", "退款", transcript, usage)
        transcript.append({"user": line, "agent": "好的"})
        assert line
        assert not done
    assert usage.user_simulator == 200 and usage.calls_user == 4


async def test_done_marker_ends_the_conversation() -> None:
    llm = ScriptedUserLLM(["确认【结束】"])
    sim = LiveUserSimulator(llm)  # type: ignore[arg-type]
    line, done = await sim.next_turn("x", "y", [], TokenUsage())
    assert done is True
    assert "【结束】" not in line  # the marker is stripped from what the agent sees
    assert line == "确认"


async def test_simulator_never_sees_assertions() -> None:
    """Masking contract: the prompt carries persona + goal + transcript only."""
    scenario = _refund_scenario(tool_executions={"process_refund": 1})
    llm = ScriptedUserLLM(["我要退款"])
    sim = LiveUserSimulator(llm)  # type: ignore[arg-type]
    await sim.next_turn(_persona_for(scenario), _goal_for(scenario), [], TokenUsage())
    prompt_text = "\n".join(m.content for m in llm.prompts[0])
    assert "process_refund" not in prompt_text
    assert "tool_executions" not in prompt_text
    assert "急躁的老顾客" in prompt_text


async def test_empty_reply_is_retried_then_unusable() -> None:
    llm = ScriptedUserLLM(["", "   "])
    sim = LiveUserSimulator(llm)  # type: ignore[arg-type]
    line, done = await sim.next_turn("x", "y", [], TokenUsage())
    assert line == "" and done is True  # unusable: must never reach the agent
    assert len(llm.prompts) == 2  # one retry


async def test_narration_prefix_and_quotes_are_stripped() -> None:
    llm = ScriptedUserLLM(["顾客：“我要退款”"])
    sim = LiveUserSimulator(llm)  # type: ignore[arg-type]
    line, _ = await sim.next_turn("x", "y", [], TokenUsage())
    assert line == "我要退款"


async def test_overlong_reply_is_unusable() -> None:
    class OneShotLLM(ScriptedUserLLM):
        async def generate(self, messages: Any, *args: Any, **kwargs: Any) -> LLMResponse:
            self.prompts.append(list(messages))
            return LLMResponse(content="退" * 500, model=self.model, usage={"total_tokens": 1})

    sim = LiveUserSimulator(OneShotLLM([]))  # type: ignore[arg-type]
    line, _ = await sim.next_turn("x", "y", [], TokenUsage())
    assert line == ""


def test_persona_and_goal_parsed_from_notes() -> None:
    scenario = _refund_scenario()
    assert _persona_for(scenario) == "急躁的老顾客"
    assert _goal_for(scenario) == "把 ORD1001 退了"


def test_default_goal_derives_from_first_turn() -> None:
    scenario = Scenario(id="x", category="normal", turns=[ScriptedTurn("查订单")])
    assert "查订单" in _goal_for(scenario)
    assert _persona_for(scenario)  # non-empty default


# ---------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------


async def test_accounting_llm_reads_usage_from_generate() -> None:
    inner = ScriptedUserLLM(["好的"], tokens_per_call=77)
    usage = TokenUsage()
    wrapped = AccountingLLM(inner, usage)  # type: ignore[arg-type]
    await wrapped.generate([LLMMessage(role="user", content="hi")])
    assert usage.agent == 77 and usage.calls_agent == 1


async def test_accounting_llm_estimates_stream_from_characters() -> None:
    class StreamingLLM(ScriptedUserLLM):
        async def generate_stream(self, messages: Any, *args: Any, **kwargs: Any):
            for chunk in ("你", "好", "呀"):
                yield chunk

    usage = TokenUsage()
    wrapped = AccountingLLM(StreamingLLM([]), usage)  # type: ignore[arg-type]
    chunks = [c async for c in wrapped.generate_stream([LLMMessage(role="user", content="abc")])]
    assert chunks == ["你", "好", "呀"]
    # prompt chars (3) + emitted chars (3)
    assert usage.agent == 6 and usage.calls_agent == 1


# ---------------------------------------------------------------------------
# Live scenario end to end against the real graph (stub LLMs only)
# ---------------------------------------------------------------------------


async def test_live_scenario_refund_executes_exactly_once() -> None:
    """The scripted customer walks the refund; the agent is the stage-A
    recording stub; the shared grader counts one execution."""
    chat, registry, handoff, _, _history = build_farm_harness()
    user_llm = ScriptedUserLLM(["我要退款", "ORD1001", "质量问题", "确认"])
    sim = LiveUserSimulator(user_llm)  # type: ignore[arg-type]
    scenario = _refund_scenario(tool_executions={"process_refund": 1})
    usage = TokenUsage()
    result = await run_live_scenario(
        scenario,
        sim,
        chat,
        registry,
        handoff,
        1,
        usage,
        persona="急躁",
        goal="退款",
        max_turns=8,
        token_budget=10_000,
    )
    assert result.passed, result.violations
    # 4 scripted lines, then the stub's default wrap-up ("【结束】…") ends
    # the conversation on turn 5 — every call is accounted, including the last.
    assert result.usage["user_simulator_tokens"] == 250
    assert result.usage["user_simulator_calls"] == 5
    assert result.stopped_early is None  # the done marker ended it, not a cap
    # The closing line is delivered to the agent too (the customer's last
    # words deserve a reply), so it counts as a turn in the transcript.
    assert result.turns == 5


async def test_live_scenario_token_budget_stops_early() -> None:
    chat, registry, handoff, _, _history = build_farm_harness()
    user_llm = ScriptedUserLLM(["我要退款"] * 10, tokens_per_call=6_000)
    sim = LiveUserSimulator(user_llm)  # type: ignore[arg-type]
    usage = TokenUsage()
    result = await run_live_scenario(
        _refund_scenario(),
        sim,
        chat,
        registry,
        handoff,
        1,
        usage,
        persona="x",
        goal="y",
        max_turns=8,
        token_budget=10_000,
    )
    assert result.stopped_early == "token_budget"
    assert usage.total <= 12_000  # two calls at 6k: budget crossed, not overshot wildly
    assert result.turns < 8


async def test_live_scenario_max_turns_cap() -> None:
    chat, registry, handoff, _, _history = build_farm_harness()
    user_llm = ScriptedUserLLM(["还在吗"] * 20)
    sim = LiveUserSimulator(user_llm)  # type: ignore[arg-type]
    result = await run_live_scenario(
        _refund_scenario(),
        sim,
        chat,
        registry,
        handoff,
        1,
        TokenUsage(),
        persona="x",
        goal="y",
        max_turns=3,
        token_budget=10_000,
    )
    assert result.stopped_early == "max_turns"
    assert result.turns == 3


async def test_live_scenario_grades_double_execution() -> None:
    """A wrong expectation surfaces through the shared grader's taxonomy."""
    chat, registry, handoff, _, _history = build_farm_harness()
    user_llm = ScriptedUserLLM(["我要退款", "ORD1001", "质量问题", "确认"])
    sim = LiveUserSimulator(user_llm)  # type: ignore[arg-type]
    scenario = _refund_scenario(tool_executions={"process_refund": 2})
    result = await run_live_scenario(
        scenario,
        sim,
        chat,
        registry,
        handoff,
        1,
        TokenUsage(),
        persona="x",
        goal="y",
        max_turns=8,
        token_budget=10_000,
    )
    assert not result.passed
    assert result.failure_category == "confirm_lost"


async def test_ledger_isolated_per_scenario_harness() -> None:
    """Each live scenario builds its own harness, so ledgers never bleed."""
    chat_a, reg_a, h_a, _, _ha = build_farm_harness()
    chat_b, reg_b, h_b, _, _hb = build_farm_harness()
    assert reg_a is not reg_b and h_a is not h_b
    sim = LiveUserSimulator(ScriptedUserLLM(["我要退款", "ORD1001", "质量问题", "确认"]))  # type: ignore[arg-type]
    await run_live_scenario(
        _refund_scenario(tool_executions={"process_refund": 1}),
        sim,
        chat_a,
        reg_a,
        h_a,
        1,
        TokenUsage(),
        persona="x",
        goal="y",
        max_turns=8,
        token_budget=10_000,
    )
    assert len(reg_a.call_ledger) == 1
    assert len(reg_b.call_ledger) == 0  # untouched harness


@pytest.mark.parametrize("budget", [0, -1])
async def test_zero_budget_stops_before_any_turn(budget: int) -> None:
    chat, registry, handoff, _, _history = build_farm_harness()
    llm = ScriptedUserLLM(["我要退款"])
    sim = LiveUserSimulator(llm)  # type: ignore[arg-type]
    result = await run_live_scenario(
        _refund_scenario(),
        sim,
        chat,
        registry,
        handoff,
        1,
        TokenUsage(),
        persona="x",
        goal="y",
        max_turns=8,
        token_budget=budget,
    )
    assert result.stopped_early == "token_budget"
    assert result.turns == 0
    assert len(llm.prompts) == 0  # the simulator was never even called
