"""Confirmation gate for irreversible tools + per-user order authorization.

Industry baseline (Sierra / Intercom Fin): an agent must never execute a
money-moving or otherwise irreversible action without an explicit user
confirmation, and tool calls must be scoped to the caller's own data.
"""

import time
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from app.config.settings import settings
from app.services.dialogue.nodes import NodeFactory
from app.services.dialogue.state import DialogueState
from app.services.dialogue.tools import (
    DEFAULT_TOOLS,
    MOCK_ORDERS,
    REFUND_AUTO_THRESHOLD,
    ToolRegistry,
    create_default_tool_registry,
)


def _make_factory(tool_registry: ToolRegistry | None = None) -> NodeFactory:
    """NodeFactory with stub services and a real (or injected) registry."""
    intent_detector = Mock()
    intent_detector.detect_with_confidence = AsyncMock()
    return NodeFactory(
        intent_detector=intent_detector,
        slot_filler=Mock(),
        tool_registry=tool_registry if tool_registry is not None else Mock(),
        retrieval_pipeline={},
        llm_service=None,
        guardrail_service=None,
        graph_retrieval_service=None,
    )


# ── Tool registry: confirmation flags ─────────────────────────────────────


class TestConfirmationFlags:
    def test_irreversible_tools_require_confirmation(self):
        flags = {tool.intent: tool.requires_confirmation for tool in DEFAULT_TOOLS}
        assert flags["refund"] is True
        assert flags["return"] is True

    def test_read_only_tools_execute_immediately(self):
        flags = {tool.intent: tool.requires_confirmation for tool in DEFAULT_TOOLS}
        assert flags["query_order"] is False
        assert flags["track_shipping"] is False
        assert flags["complaint"] is False


# ── execute_tool_node: the gate ───────────────────────────────────────────


class TestConfirmationGate:
    async def test_refund_stages_action_instead_of_executing(self):
        """Slots complete must NOT run the refund handler — only stage it."""
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]  # would fail if awaited
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "refund",
            "filled_slots": {"order_id": "ORD1001", "reason": "质量问题"},
            "pending_slots": [],
            "user_id": 1,
            "message": "订单 ORD1001 有质量问题，我要退款",
        }
        updates = await factory.execute_tool_node(state)

        registry.execute.assert_not_awaited()
        assert updates["pending_confirmation"]["intent"] == "refund"
        assert updates["pending_confirmation"]["args"]["order_id"] == "ORD1001"
        assert "确认" in updates["response"]
        assert "取消" in updates["response"]

    async def test_english_turn_gets_english_confirmation(self):
        """The gate's language follows the turn: an English user must be
        asked to confirm in English, never handed Chinese copy for a
        money-moving decision."""
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "refund",
            "filled_slots": {"order_id": "ORD1001", "reason": "arrived damaged"},
            "pending_slots": [],
            "user_id": 1,
            "message": "I want a refund for order ORD1001, it arrived damaged",
        }
        updates = await factory.execute_tool_node(state)

        registry.execute.assert_not_awaited()
        assert updates["pending_confirmation"]["intent"] == "refund"
        response = updates["response"]
        assert "confirm" in response.lower()
        assert "cancel" in response.lower()
        assert "Refund" in response
        # English copy means English: no zh-only ask left over.
        assert "确认" not in response
        assert "取消" not in response

    async def test_gate_overwrites_stale_pending_confirmation(self):
        """A leftover staged action must not bypass the gate for a new one."""
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "refund",
            "filled_slots": {"order_id": "ORD1002", "reason": "不想要了"},
            "pending_slots": [],
            "pending_confirmation": {"intent": "refund", "args": {"order_id": "OLD"}},
            "user_id": 1,
        }
        updates = await factory.execute_tool_node(state)

        assert updates["pending_confirmation"]["args"]["order_id"] == "ORD1002"

    async def test_read_only_tool_runs_and_clears_pending(self):
        registry = create_default_tool_registry()
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "query_order",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": [],
            "pending_confirmation": {"intent": "refund", "args": {}},
            "user_id": 1,
        }
        updates = await factory.execute_tool_node(state)

        assert updates["tool_result"]["status"] == "shipped"
        assert updates["pending_confirmation"] is None

    def test_after_execute_tool_routes_to_end_when_staged(self):
        assert (
            NodeFactory.after_execute_tool({"pending_confirmation": {"intent": "refund"}})
            == "confirm"
        )
        assert NodeFactory.after_execute_tool({"pending_confirmation": None}) == "done"
        assert NodeFactory.after_execute_tool({}) == "done"


# ── Meta intent: confirm executes, deny/cancel discards ──────────────────


class TestMetaIntentResolution:
    async def test_confirm_executes_staged_action(self):
        registry = create_default_tool_registry()
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "confirm",
            "message": "确认",
            "user_id": 1,
            "pending_confirmation": {
                "intent": "refund",
                "args": {"order_id": "ORD1001", "reason": "质量问题"},
            },
        }
        updates = await factory._handle_meta_intent(state)

        assert updates["pending_confirmation"] is None
        assert updates["tool_result"]["status"] == "success"
        assert "RF" in updates["tool_result"]["refund_id"]

    async def test_confirm_with_foreign_order_fails_closed(self):
        """Staged args are re-checked against the caller at execution time."""
        registry = create_default_tool_registry()
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "confirm",
            "message": "确认",
            "user_id": 1,
            "pending_confirmation": {
                "intent": "query_order",
                "args": {"order_id": "ORD2001"},  # owned by user 2
            },
        }
        updates = await factory._handle_meta_intent(state)

        assert "not accessible" in updates["tool_result"]["error"]

    async def test_deny_discards_staged_action(self):
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "deny",
            "pending_confirmation": {"intent": "refund", "args": {}},
        }
        updates = await factory._handle_meta_intent(state)

        registry.execute.assert_not_awaited()
        assert updates["pending_confirmation"] is None
        assert "取消" in updates["response"]

    async def test_cancel_discards_staged_action(self):
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {
            "intent": "cancel",
            "pending_confirmation": {"intent": "return", "args": {}},
        }
        updates = await factory._handle_meta_intent(state)

        registry.execute.assert_not_awaited()
        assert updates["pending_confirmation"] is None

    @pytest.mark.parametrize(
        ("intent", "expected"),
        [
            ("cancel", "已取消当前操作。"),
            ("deny", "好的，已取消。请问还有什么可以帮您的？"),
            ("confirm", "好的，已确认。请稍等，我正在为您处理。"),
        ],
    )
    async def test_state_without_a_message_keeps_the_chinese_copy(self, intent, expected):
        """Control replies follow the turn; a hand-built state has no turn to follow."""
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]
        factory = _make_factory(tool_registry=registry)

        state: DialogueState = {"intent": intent}
        updates = await factory._handle_meta_intent(state)

        registry.execute.assert_not_awaited()
        assert updates["response"] == expected


# ── Per-user authorization on order-scoped tools ─────────────────────────


class TestOrderOwnership:
    def setup_method(self):
        self.registry = create_default_tool_registry()

    async def test_own_order_succeeds(self):
        result = await self.registry.execute("query_order", {"order_id": "ORD1001"}, user_id=1)
        assert result.success is True
        assert result.data["total_amount"] == MOCK_ORDERS["ORD1001"]["total_amount"]

    async def test_other_users_order_is_denied(self):
        result = await self.registry.execute(
            "query_order",
            {"order_id": "ORD2001"},
            user_id=1,  # owner is user 2
        )
        assert result.success is False
        assert "not accessible" in result.message

    async def test_refund_on_foreign_order_is_denied(self):
        result = await self.registry.execute(
            "refund", {"order_id": "ORD2001", "reason": "质量问题"}, user_id=1
        )
        assert result.success is False

    async def test_unknown_order_reports_not_found(self):
        result = await self.registry.execute("query_order", {"order_id": "ORD9999"}, user_id=1)
        assert result.success is False
        assert "not found" in result.message

    async def test_anonymous_caller_passes_in_demo_mode(self):
        result = await self.registry.execute("query_order", {"order_id": "ORD1001"})
        assert result.success is True

    async def test_refund_over_threshold_escalates(self):
        # confirmed=True: the registry refuses a financial tool without it.
        # This test exercises the handler's escalation branch, i.e. a
        # refund the user HAS confirmed, so it states that explicitly.
        result = await self.registry.execute(
            "refund", {"order_id": "ORD3001", "reason": "质量问题"}, user_id=3, confirmed=True
        )
        assert result.success is True  # tool ran, but escalated instead of paying
        assert result.data["status"] == "escalated"
        assert result.data["amount"] > REFUND_AUTO_THRESHOLD

    async def test_user_id_is_injected_into_handler_args(self):
        seen: list[dict[str, Any]] = []

        def spying_handler(args: dict[str, Any]) -> dict[str, Any]:
            seen.append(args)
            return {"ok": True}

        registry = ToolRegistry()
        from app.services.dialogue.tools import ToolDefinition

        registry.register(
            ToolDefinition(
                name="spy",
                intent="query_order",
                description="spy",
                required_slots=[],
                handler=spying_handler,
            )
        )
        await registry.execute("query_order", {"order_id": "ORD1001"}, user_id=7)
        assert seen[0]["user_id"] == 7


# ── Full graph: two-turn refund → confirm conversation ───────────────────


def _build_graph(second_intent: str) -> Any:
    """Compile a graph whose detector returns refund, then ``second_intent``."""
    from app.services.dialogue.graph import build_dialogue_graph

    detector = Mock()
    detector.detect_with_confidence = AsyncMock(
        side_effect=[
            Mock(intent=Mock(value="refund"), confidence=0.99),
            Mock(intent=Mock(value=second_intent), confidence=0.99),
        ]
    )
    return build_dialogue_graph(
        intent_detector=detector,
        slot_filler=None,
        tool_registry=create_default_tool_registry(),
        retrieval_pipeline={},
        llm_service=None,
    )


class TestGraphConfirmationFlow:
    async def test_refund_then_confirm_executes_once(self):
        graph = _build_graph("confirm")
        config = {"configurable": {"thread_id": "confirm-flow-1"}}

        turn1 = await graph.ainvoke(
            {
                "message": "我要退款，订单号ORD1001，原因是质量问题",
                "session_id": 1,
                "user_id": 1,
            },
            config,
        )
        # Gate engaged: staged action, fixed-template question, no execution.
        assert turn1["pending_confirmation"]["args"]["order_id"] == "ORD1001"
        assert "确认" in turn1["response"]
        assert "tool_result" not in turn1 or not turn1.get("tool_result")

        turn2 = await graph.ainvoke({"message": "确认"}, config)
        assert turn2["pending_confirmation"] is None
        assert turn2["tool_result"]["status"] == "success"

    async def test_refund_then_deny_discards(self):
        graph = _build_graph("deny")
        config = {"configurable": {"thread_id": "deny-flow-1"}}

        turn1 = await graph.ainvoke(
            {
                "message": "我要退款，订单号ORD1002，原因是质量问题",
                "session_id": 1,
                "user_id": 1,
            },
            config,
        )
        assert turn1["pending_confirmation"] is not None

        turn2 = await graph.ainvoke({"message": "不要了"}, config)
        assert turn2["pending_confirmation"] is None
        assert "取消" in turn2["response"]

    async def test_refund_then_cancel_discards(self):
        graph = _build_graph("cancel")
        config = {"configurable": {"thread_id": "cancel-flow-1"}}

        turn1 = await graph.ainvoke(
            {
                "message": "我要退款，订单号ORD1002，原因是质量问题",
                "session_id": 1,
                "user_id": 1,
            },
            config,
        )
        assert turn1["pending_confirmation"] is not None

        turn2 = await graph.ainvoke({"message": "取消"}, config)
        assert turn2["pending_confirmation"] is None
        assert "取消" in turn2["response"]


# ── Confirmation expiry: a staged action must not live forever ───────────


class TestConfirmationExpiry:
    """Review 2026-09-26 #9: staged irreversible actions had no expiry —
    a refund staged on Monday would still execute on a bare 确认 on
    Thursday. Staged actions now carry ``staged_at``; confirming after
    CONFIRMATION_TTL_SECONDS discards the action instead of executing.
    Legacy checkpoints without the field keep executing (compat), and
    TTL=0 restores the never-expire behavior."""

    def _confirm_state(self, staged_at: float | None, message: str = "确认") -> DialogueState:
        pending: dict[str, Any] = {
            "intent": "refund",
            "args": {"order_id": "ORD1001", "reason": "质量问题"},
        }
        if staged_at is not None:
            pending["staged_at"] = staged_at
        return {
            "intent": "confirm",
            "message": message,
            "user_id": 1,
            "pending_confirmation": pending,
        }

    async def test_expired_staged_action_is_discarded_not_executed(self):
        """The acceptance the review demanded: tool executions must be
        zero when the staged action has gone stale."""
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]
        factory = _make_factory(tool_registry=registry)

        ancient = time.time() - settings.CONFIRMATION_TTL_SECONDS - 60
        updates = await factory._handle_meta_intent(self._confirm_state(ancient))

        registry.execute.assert_not_awaited()
        assert updates["pending_confirmation"] is None
        assert "超时" in updates["response"]
        assert "未执行" in updates["response"]

    async def test_fresh_staged_action_still_executes(self):
        registry = create_default_tool_registry()
        factory = _make_factory(tool_registry=registry)

        updates = await factory._handle_meta_intent(self._confirm_state(time.time()))

        assert updates["pending_confirmation"] is None
        assert updates["tool_result"]["status"] == "success"

    async def test_legacy_staged_action_without_timestamp_still_executes(self):
        """Checkpoints written before this change have no staged_at —
        they must not become permanently un-executable."""
        registry = create_default_tool_registry()
        factory = _make_factory(tool_registry=registry)

        updates = await factory._handle_meta_intent(self._confirm_state(None))

        assert updates["pending_confirmation"] is None
        assert updates["tool_result"]["status"] == "success"

    async def test_ttl_zero_disables_expiry(self):
        registry = create_default_tool_registry()
        factory = _make_factory(tool_registry=registry)

        ancient = time.time() - 86_400
        with patch.object(settings, "CONFIRMATION_TTL_SECONDS", 0):
            updates = await factory._handle_meta_intent(self._confirm_state(ancient))

        assert updates["pending_confirmation"] is None
        assert updates["tool_result"]["status"] == "success"

    async def test_expiry_copy_follows_turn_language(self):
        registry = create_default_tool_registry()
        registry.execute = AsyncMock()  # type: ignore[method-assign]
        factory = _make_factory(tool_registry=registry)

        ancient = time.time() - settings.CONFIRMATION_TTL_SECONDS - 60
        updates = await factory._handle_meta_intent(
            self._confirm_state(ancient, message="Yes, confirm it please")
        )

        registry.execute.assert_not_awaited()
        assert "expired" in updates["response"]


@pytest.mark.parametrize("message", ["确认", "confirm"], ids=["zh", "en"])
@pytest.mark.parametrize("ticket_state", ["created", "failed", "unwired"])
async def test_large_refund_confirmation_records_actual_handoff_before_reply(
    message: str, ticket_state: str
) -> None:
    """A review decision is not a recorded request until the ticket exists."""
    import asyncio

    registry = create_default_tool_registry()
    factory = _make_factory(tool_registry=registry)
    handoff = Mock()
    handoff.create_ticket_for_session = AsyncMock(
        return_value={
            "ticket_id": 42 if ticket_state == "created" else None,
            "queue_position": 1 if ticket_state == "created" else None,
            "reused": False,
        }
    )
    factory._handoff_service = None if ticket_state == "unwired" else handoff
    factory._call_llm = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("A model must not invent the refund review outcome")
    )
    queue: asyncio.Queue[str] = asyncio.Queue()
    state: DialogueState = {
        "turn_id": "refund-review-turn",
        "intent": "confirm",
        "prev_intent": "refund",
        "message": message,
        "session_id": 7,
        "user_id": 3,
        "pending_confirmation": {
            "intent": "refund",
            "args": {"order_id": "ORD3001", "reason": "damaged"},
        },
    }
    updates = await factory.generate_response_node(state, {"configurable": {"stream_queue": queue}})
    assert updates["pending_confirmation"] is None
    assert updates["task_executed"] is True
    assert updates["tool_result"]["status"] == "escalated"
    assert "refund_id" not in updates["tool_result"]
    assert updates["executed_tools"][0]["args"]["order_id"] == "ORD3001"
    assert updates["filled_slots"] == {}
    assert updates["pending_slots"] == []
    assert updates["handoff_reason"] == "refund_threshold"
    assert updates["handoff_outcome"] == ("queued" if ticket_state == "created" else "failed")
    assert updates["intent"] == "handoff"
    if ticket_state != "unwired":
        call = handoff.create_ticket_for_session.await_args
        assert call is not None
        assert call.kwargs["reason"] == "refund_threshold"
        assert call.kwargs["session_id"] == 7
        assert call.kwargs["user_id"] == 3
        context = call.kwargs["context"]
        assert context["filled_slots"]["order_id"] == "ORD3001"
        assert context["last_tool_result"]["amount"] == 1299
        assert context["bot_executed_tools"] == updates["executed_tools"]
    if ticket_state == "created":
        assert updates["handoff_ticket_id"] == 42
        assert "#42" in updates["response"]
    else:
        assert not updates.get("handoff_ticket_id")
        assert "#" not in updates["response"]
    expected = "尚未执行退款" if message == "确认" else "no refund has been issued"
    assert expected in updates["response"]
    assert queue.get_nowait() == updates["response"]
    assert queue.empty()


@pytest.mark.parametrize("intent", ["cancel", "deny"])
async def test_cancelling_an_unsubmitted_refund_review_discards_its_retry_context(intent: str):
    factory = _make_factory(tool_registry=create_default_tool_registry())
    updates = await factory._handle_meta_intent(
        {
            "intent": intent,
            "message": "cancel" if intent == "cancel" else "no",
            "pending_refund_review": {
                "trigger": "refund_threshold",
                "filled_slots": {"order_id": "ORD3001"},
                "last_tool_result": {"status": "escalated", "amount": 1299},
            },
        }
    )
    assert updates["pending_refund_review"] is None
