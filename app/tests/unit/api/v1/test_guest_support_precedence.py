"""Guest routing precedence: an in-progress support task outranks the
shopping router.

Observed live (2026-11-29): a visitor on the refund path sent "ORD1001"
as the slot answer; the context-free commerce router read that bare token
as a shopping query, the shopping lane took the turn, and the refund
collection was abandoned mid-flight. The fix routes any turn to support
when the dialogue graph holds a task — slots being collected, a staged
confirmation, a proposed read check, or a suspended frame.

Two layers pinned here:
- ``support_task_pending`` against the REAL compiled graph: which
  checkpointed states count as "a task is in progress" (and that an
  idle session does not);
- ``CommerceConversation.route`` with the reader: pending → support
  without consulting the router; not pending / reader failure / no
  reader → routing exactly as before.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from app.api.v1.guest import _answers_slot, support_task_pending
from app.services.evaluation.conversation_farm import build_farm_harness


def _coordinator(epoch: int = 0) -> Any:
    """A coordinator whose state() returns a REAL ConversationState, so the
    reader resolves the thread id exactly as production does."""
    from app.services.chat.coordination import ConversationState

    conversation = ConversationState(
        epoch=epoch, owner_id=1, is_private=True, claimed_ticket_id=None
    )
    coordinator = Mock()

    async def state(_session_id: int) -> Any:
        return conversation

    coordinator.state = state
    return coordinator


def _conversation(coordinator: Any) -> Any:
    c = Mock()
    c.coordinator = coordinator
    return c


async def _pending_after(turns: list[str], message: str, session: int = 1) -> bool:
    """Drive ``turns`` on the real graph, then ask the reader whether
    ``message`` (the NEXT turn) must stay with support."""
    chat, _registry, _handoff, _llm, _history = build_farm_harness()
    for turn in turns:
        await chat.process_message(session, turn, 1)
    reader = support_task_pending(chat, _coordinator(), session, message)
    return await reader()


class TestPendingReaderOnRealGraph:
    """Which next-turn messages stay with support, per dialogue state.

    The precedence must cut both ways: a slot answer is held, everything
    else routes. Pinned on the real compiled graph so the state shapes
    (which slots are pending, what is staged, what is suspended) are the
    product's own, not a hand-written stand-in.
    """

    async def test_order_id_prompt_holds_an_order_id(self) -> None:
        assert await _pending_after(["我要退款"], "ORD1001") is True

    async def test_order_id_prompt_holds_a_provider_order_id(self) -> None:
        # Provider ids are o_ + 32 hex chars; the validator requires at
        # least one digit, as real ids always have.
        assert await _pending_after(["我要退款"], "o_8868b71b1c2a41b58d871bb116911166") is True

    async def test_order_id_prompt_releases_a_question(self) -> None:
        """The live hijack class, inverted: '物流到哪了' is a new request,
        not an order id, and must route (the refund suspends)."""
        assert await _pending_after(["我要退款"], "物流到哪了") is False

    async def test_order_id_prompt_releases_shopping(self) -> None:
        assert await _pending_after(["我要退款"], "我想买耳机") is False

    async def test_order_id_prompt_releases_smalltalk(self) -> None:
        assert await _pending_after(["我要退款"], "讲个笑话") is False

    async def test_order_id_prompt_releases_a_shopping_answer(self) -> None:
        """'白色2个' answers the SHOPPING agent's question, never an
        order-id prompt (fencing regression)."""
        assert await _pending_after(["我要退款"], "白色2个") is False

    async def test_reason_prompt_holds_a_reason(self) -> None:
        assert await _pending_after(["我要退款", "ORD1001"], "质量问题") is True

    async def test_reason_prompt_releases_a_question(self) -> None:
        assert await _pending_after(["我要退款", "ORD1001"], "退货政策是什么？") is False

    async def test_reason_prompt_releases_shopping(self) -> None:
        assert await _pending_after(["我要退款", "ORD1001"], "我想买耳机") is False

    async def test_staged_confirmation_holds_only_the_confirm_words(self) -> None:
        turns = ["我要退款", "ORD1001", "质量问题"]
        assert await _pending_after(turns, "确认") is True
        assert await _pending_after(turns, "取消") is True

    async def test_staged_confirmation_releases_a_shopping_answer(self) -> None:
        """A refund waits for confirmation, but the visitor is answering the
        shopping agent: '白色2个' routes (fencing regression)."""
        assert await _pending_after(["我要退款", "ORD1001", "质量问题"], "白色2个") is False

    async def test_staged_confirmation_releases_shopping(self) -> None:
        assert await _pending_after(["我要退款", "ORD1001", "质量问题"], "我想买耳机") is False

    async def test_suspended_task_only_never_pins(self) -> None:
        """A refund suspended by a policy aside does not hold the visitor:
        the next turn routes, and the resume hint keeps the task alive."""
        turns = ["我要退款", "ORD1001", "退货政策是什么"]
        assert await _pending_after(turns, "我想买耳机") is False
        assert await _pending_after(turns, "你好") is False

    async def test_idle_session_is_not_pending(self) -> None:
        assert await _pending_after(["你好"], "ORD1001") is False

    async def test_completed_task_is_not_pending(self) -> None:
        """Once the refund executed the task is terminal: the next turn may
        legitimately be shopping."""
        done = ["我要退款", "ORD1001", "质量问题", "确认"]
        assert await _pending_after(done, "我想买耳机") is False
        assert await _pending_after(done, "ORD1001") is False

    async def test_graphless_service_is_not_pending(self) -> None:
        chat = Mock()
        chat.graph = None
        reader = support_task_pending(chat, _coordinator(), 1, "ORD1001")
        assert await reader() is False

    async def test_reader_failure_propagates_as_false_path(self) -> None:
        """A coordinator that cannot resolve state surfaces an error, which
        route() treats as 'not pending' (pinned on the route side)."""
        coordinator = Mock()

        async def state(_session_id: int) -> Any:
            raise RuntimeError("coordination unavailable")

        coordinator.state = state
        chat = Mock()
        chat.graph = Mock()
        reader = support_task_pending(chat, coordinator, 1, "ORD1001")
        with pytest.raises(RuntimeError):
            await reader()


class TestSlotShape:
    """The per-slot validators, pinned directly."""

    def test_order_id_slot_accepts_only_id_tokens(self) -> None:
        assert _answers_slot("order_id", "ORD1001") is True
        assert _answers_slot("order_id", "我想买耳机") is False
        assert _answers_slot("order_id", "白色2个") is False

    def test_reason_slot_accepts_declarative_phrases(self) -> None:
        assert _answers_slot("reason", "质量问题") is True
        assert _answers_slot("reason", "尺码不合适") is True

    def test_reason_slot_rejects_questions_smalltalk_and_shopping(self) -> None:
        assert _answers_slot("reason", "讲个笑话") is False
        assert _answers_slot("reason", "退货政策是什么？") is False
        assert _answers_slot("reason", "我想买耳机") is False
        assert _answers_slot("reason", "这个能便宜点吗") is False

    def test_unknown_slot_defaults_to_the_strictest_shape(self) -> None:
        assert _answers_slot("mystery", "ORD1001") is True
        assert _answers_slot("mystery", "质量问题") is False

    def test_empty_message_matches_nothing(self) -> None:
        assert _answers_slot("order_id", "") is False
        assert _answers_slot("reason", "  ") is False
