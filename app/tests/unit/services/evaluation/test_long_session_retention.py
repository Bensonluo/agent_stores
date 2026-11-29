"""Long-session context retention: measured, not assumed.

Blind spot this closes: every demo conversation is a few turns long, so
"does the agent still remember the order number the customer gave
earlier?" was never measured. It turns out the decay point is not at
turn 30 — it is at turn 4, because the per-turn history window is a
fixed short list of recent messages.

What is measured here (keyless, deterministic, real compiled graph with
an in-memory history provider):

- the history window is fixed-length: past it, an entity stated earlier
  leaves the model's view, and no amount of further turns changes that;
- the decay point moves with ``HISTORY_WINDOW_TURNS`` (the setting that
  replaced a hardcoded 6) — raising it keeps context longer;
- the ordering is newest-kept: it is the OLDEST turns that fall out, so
  a later restatement survives when the original is gone.

The recording LLM is wrapped to capture the whole message list per call,
because history reaches the model as preceding messages, not as text in
the final prompt — reading only the last message would (and did) hide
history entirely.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest

from app.config.settings import settings
from app.services.evaluation.conversation_farm import InMemoryHistory, build_farm_harness
from app.services.llm.base import LLMMessage


class _FullCapture:
    """Wraps the harness recording LLM to keep every message list per call.

    With history wired the query rewriter also fires (it condenses the
    latest message against prior turns) — a different system prompt.
    ``last`` skips it so retention is measured on the call that answers.
    """

    REWRITER_MARK = "查询改写器"

    def __init__(self, llm: Any) -> None:
        self._llm = llm
        self.calls: list[list[str]] = []
        orig = cast(Callable[[list[LLMMessage]], str], llm._answer)

        def capture(messages: list[LLMMessage]) -> str:
            self.calls.append([m.content for m in messages])
            return orig(messages)

        llm._answer = capture

    def last(self) -> list[str]:
        """The last generation call's messages (rewriter calls skipped)."""
        generations = [c for c in self.calls if not c[0].startswith(self.REWRITER_MARK)]
        if generations:
            return generations[-1]
        return self.calls[-1] if self.calls else []


ENTITY = "ORD1001"
STATEMENT = f"退换货有什么规定，我的订单号是 {ENTITY}"
FILLERS = ["退换货有什么规定", "保修条款是什么"]


async def _run_session(
    filler_turns: int, *, statement_turn: int = 0, restate_at: int | None = None
) -> list[str]:
    """Drive a session: one entity statement + N filler turns, optionally
    restating the entity at a later turn. Returns the final call's messages."""
    chat, _registry, _handoff, llm, history = build_farm_harness(with_history=True)
    capture = _FullCapture(llm)
    assert history is not None
    script: list[str] = []
    for index in range(filler_turns + 2):
        if index == statement_turn:
            script.append(STATEMENT)
        elif restate_at is not None and index == restate_at:
            script.append(f"再确认一下，订单号还是 {ENTITY}")
        else:
            script.append(FILLERS[index % len(FILLERS)])
    for message in script:
        history.record("user", message)
        response = await chat.process_message(1, message, 1)
        history.record("assistant", response.content)
    return capture.last()


@pytest.fixture(autouse=True)
def _rewriter_off() -> Iterator[None]:
    """Same doctrine as run_farm: the recording stub answers the rewriter
    with a canned chitchat line, which would be searched verbatim and find
    nothing. The real rewriter is a model value; retention is measured with
    retrieval on the raw message."""
    original = settings.QUERY_REWRITE_ENABLED
    settings.QUERY_REWRITE_ENABLED = False
    try:
        yield
    finally:
        settings.QUERY_REWRITE_ENABLED = original


def _entity_visible(messages: list[str]) -> bool:
    return any(ENTITY in message for message in messages)


async def _history_message_count(messages: list[str]) -> int:
    # system persona (1) + history + the current user message (1)
    return max(0, len(messages) - 2)


class TestDecayCurve:
    async def test_entity_visible_while_within_window(self) -> None:
        assert _entity_visible(await _run_session(filler_turns=1))

    async def test_entity_lost_once_window_passes(self) -> None:
        """The decay point: with the default window, an entity stated in
        turn 1 is gone from the model's view after a few filler turns."""
        assert not _entity_visible(await _run_session(filler_turns=3))

    async def test_window_is_fixed_length_not_proportional(self) -> None:
        """A 60-turn session keeps the same window as a 10-turn one — the
        graph does not grow context with session length."""
        ten = await _run_session(filler_turns=10)
        sixty = await _run_session(filler_turns=60)
        assert len(ten) == len(sixty)
        assert not _entity_visible(sixty)

    async def test_history_window_matches_the_setting(self) -> None:
        final = await _run_session(filler_turns=20)
        # Each turn records user + assistant, so the window in messages is
        # the setting's turn count (the persister reads that many rows).
        assert len(final) - 2 <= settings.HISTORY_WINDOW_TURNS + 1  # + summary slot

    async def test_raising_window_keeps_the_entity_longer(self) -> None:
        """The setting that replaced the hardcoded 6 actually moves the
        decay point: a wider window keeps a turn-1 entity through turn 8."""
        original = settings.HISTORY_WINDOW_TURNS
        try:
            settings.HISTORY_WINDOW_TURNS = 24
            assert _entity_visible(await _run_session(filler_turns=8))
        finally:
            settings.HISTORY_WINDOW_TURNS = original

    async def test_newest_turns_are_kept_oldest_fall_out(self) -> None:
        """It is the oldest turns that leave: a later restatement survives
        after the original statement is gone."""
        final = await _run_session(filler_turns=8, restate_at=9)
        assert _entity_visible(final)
        assert any("再确认一下" in message for message in final)


class TestHarnessHistoryWiring:
    def test_default_harness_has_no_history_provider(self) -> None:
        """Off by default: existing scenarios stay on their original path
        (a history provider also changes shared-cache eligibility)."""
        _chat, _registry, _handoff, _llm, history = build_farm_harness()
        assert history is None

    def test_in_memory_history_returns_a_copy(self) -> None:
        history = InMemoryHistory()
        history.record("user", "hi")

        async def read() -> list[LLMMessage]:
            return await history.provider(1)

        import asyncio

        first = asyncio.run(read())
        first.append(LLMMessage(role="user", content="mutated"))
        assert len(history.turns) == 1  # callers cannot mutate the store
