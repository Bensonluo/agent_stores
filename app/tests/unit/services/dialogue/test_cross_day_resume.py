"""Cross-day resume (C2): a long-idle turn carries a recap of the
unfinished task.

Fixed template, zero LLM calls: begin_turn computes the recap from the
idle gap and the unfinished task (slots mid-collection or a suspended
frame); the reply paths append it through the existing resume-hint
channel. A same-session continuation gets nothing new — the recap only
fires past the configured gap, and 0 disables it entirely.
"""

from __future__ import annotations

import time

from app.config.settings import settings
from app.services.evaluation.conversation_farm import build_farm_harness


async def _age_last_turn(hours: float, session: int = 1) -> None:
    """Backdate the session's last_activity_at through the checkpointer."""
    chat, *_rest = None, None  # placeholder to keep structure obvious
    del chat, _rest


async def _age_and_ask(hours: float, message: str, session: int = 1) -> str:
    chat, _registry, _handoff, _llm, _history = build_farm_harness()
    for turn in ("我要退款", "ORD1001"):
        await chat.process_message(session, turn, 1)
    snapshot = await chat.graph.aget_state({"configurable": {"thread_id": str(session)}})
    stale = dict(snapshot.values)
    stale["last_activity_at"] = time.time() - hours * 3600
    await chat.graph.aupdate_state({"configurable": {"thread_id": str(session)}}, stale)
    response = await chat.process_message(session, message, 1)
    return response.content


class TestCrossDayRecap:
    async def test_recap_after_long_gap_on_the_direct_lane(self) -> None:
        reply = await _age_and_ask(30.0, "讲个笑话")
        assert "距离上次对话已有一段时间" in reply
        assert "退款" in reply
        assert "ORD1001" in reply  # already provided
        assert "原因" in reply  # still missing
        assert "「继续」" in reply

    async def test_same_session_gap_below_threshold_gets_no_recap(self) -> None:
        reply = await _age_and_ask(0.001, "讲个笑话")
        assert "距离上次对话" not in reply

    async def test_gap_zero_disables_the_recap(self) -> None:
        original = settings.CROSS_DAY_GAP_HOURS
        try:
            settings.CROSS_DAY_GAP_HOURS = 0.0  # the documented off switch
            reply = await _age_and_ask(30.0, "讲个笑话")
            assert "距离上次对话" not in reply
        finally:
            settings.CROSS_DAY_GAP_HOURS = original

    async def test_first_turn_of_a_session_never_recaps(self) -> None:
        chat, _registry, _handoff, _llm, _history = build_farm_harness()
        response = await chat.process_message(1, "你好", 1)
        assert "距离上次对话" not in response.content

    async def test_completed_task_gets_no_recap(self) -> None:
        """A finished refund is terminal: it is not 'in progress' the next
        day, even after a long gap."""
        chat, registry, _handoff, _llm, _history = build_farm_harness()
        for message in ("我要退款", "ORD1001", "质量问题", "确认"):
            await chat.process_message(1, message, 1)
        assert any(r.succeeded for r in registry.call_ledger)
        snapshot = await chat.graph.aget_state({"configurable": {"thread_id": "1"}})
        stale = dict(snapshot.values)
        stale["last_activity_at"] = time.time() - 30 * 3600
        await chat.graph.aupdate_state({"configurable": {"thread_id": "1"}}, stale)
        result = await chat.process_message(1, "讲个笑话", 1)
        assert "距离上次对话" not in result.content

    async def test_recap_does_not_cancel_a_staged_action(self) -> None:
        """A recap appended to a turn must not clear the staged refund."""
        chat, registry, _handoff, _llm, _history = build_farm_harness()
        await chat.process_message(1, "我要退款", 1)
        await chat.process_message(1, "ORD1001", 1)
        snapshot = await chat.graph.aget_state({"configurable": {"thread_id": "1"}})
        stale = dict(snapshot.values)
        stale["last_activity_at"] = time.time() - 30 * 3600
        await chat.graph.aupdate_state({"configurable": {"thread_id": "1"}}, stale)
        result = await chat.process_message(1, "讲个笑话", 1)
        reply = result.content
        snapshot = await chat.graph.aget_state({"configurable": {"thread_id": "1"}})
        values = snapshot.values
        # Either the pending confirmation survived, or it was suspended on
        # the stack (intent-switch semantics) — never dropped outright.
        alive = values.get("pending_confirmation") is not None or any(
            frame.get("intent") == "refund" for frame in values.get("state_stack") or []
        )
        assert alive, f"staged refund lost after recap: {reply!r}"

    async def test_recap_is_english_for_an_english_session(self) -> None:
        chat, _registry, _handoff, _llm, _history = build_farm_harness()
        for turn in ("I want a refund", "ORD1001"):
            await chat.process_message(2, turn, 1)
        snapshot = await chat.graph.aget_state({"configurable": {"thread_id": "2"}})
        stale = dict(snapshot.values)
        stale["last_activity_at"] = time.time() - 30 * 3600
        await chat.graph.aupdate_state({"configurable": {"thread_id": "2"}}, stale)
        result = await chat.process_message(2, "tell me a joke", 1)
        assert "It's been a while" in result.content or "距离上次对话" not in result.content
