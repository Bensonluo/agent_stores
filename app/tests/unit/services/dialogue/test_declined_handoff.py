"""A turn can reject escalation independently of its other support tasks."""

from unittest.mock import AsyncMock, Mock

import pytest

from app.models.enums.intent import Intent
from app.services.agent.service import AgentService
from app.services.dialogue.i18n import HANDOFF_DECLINED, detect_language
from app.services.dialogue.nodes import NodeFactory
from app.services.dialogue.tools import create_default_tool_registry, create_escalate_tool
from app.services.handoff.service import REASON_REFUND_THRESHOLD
from app.services.intent.base import IntentResult
from app.services.intent.handoff import after_handoff_refusal
from app.services.intent.rule_based import RuleBasedIntentDetector, looks_like_handoff
from app.tests.unit.services.agent.test_service import (
    ScriptedLLM,
    _final_response,
    _tool_call_response,
)
from app.tests.unit.services.dialogue.test_turn_lifecycle import _chat, _PromptLLM, _state, _turn


@pytest.mark.parametrize(
    "message",
    [
        "别转人工",
        "取消转人工",
        "不用转人工客服了",
        "请不要再给我转接人工客服",
        "转人工，还是别转人工了",
        "I don't want a human agent",
        "Please don’t transfer me to a human",
        "No need for a human agent",
        "I need a human agent, but do not transfer me to a person",
    ],
)
async def test_refusal_does_not_create_tickets_even_with_a_wrong_model_verdict(message):
    detector = Mock()
    detector.detect_with_confidence = AsyncMock(return_value=IntentResult(Intent.HANDOFF, 1.0))
    handoff = Mock(create_ticket_for_session=AsyncMock())
    chat = _chat(_PromptLLM(), intent_detector=detector, handoff_service=handoff)
    rules = RuleBasedIntentDetector()
    assert not looks_like_handoff(message)
    assert await rules.detect(message) == Intent.UNKNOWN
    assert (await rules.detect_multi(message)).primary.intent == Intent.UNKNOWN
    assert await _turn(chat, message, True) == HANDOFF_DECLINED[detect_language(message)]
    assert not (await _state(chat))["handoff_outcome"]
    handoff.create_ticket_for_session.assert_not_awaited()


@pytest.mark.parametrize(
    "message",
    [
        "不要退款，帮我转人工",
        "别转人工，还是转人工吧",
        "I don't want a refund, connect me to an agent",
        "No human agent, actually transfer me to a human",
    ],
)
async def test_other_negation_and_later_explicit_requests_still_allow_handoff(message):
    assert after_handoff_refusal(message) is None
    assert looks_like_handoff(message)
    assert await RuleBasedIntentDetector().detect(message) == Intent.HANDOFF


async def test_refusal_preserves_unrelated_slots_and_confirmation_then_expires():
    handoff = Mock(create_ticket_for_session=AsyncMock(return_value={"ticket_id": 37}))
    chat = _chat(_PromptLLM(), handoff_service=handoff)
    await _turn(chat, "我要退款", False)
    await _turn(chat, "ORD1001", False)
    await _turn(chat, "取消转人工", False)
    assert (await _state(chat))["pending_slots"] == ["reason"]
    await _turn(chat, "质量问题", False)
    staged = (await _state(chat))["pending_confirmation"]
    assert staged["intent"] == "refund"
    await _turn(chat, "不用转人工了，谢谢", False)
    assert (await _state(chat))["pending_confirmation"] == staged
    assert not (await _state(chat))["executed_tools"]
    handoff.create_ticket_for_session.assert_not_awaited()
    assert "#37" in await _turn(chat, "转人工", False)
    assert not (await _state(chat))["handoff_declined"]
    assert await _turn(chat, "取消转人工", False) == HANDOFF_DECLINED["zh"]
    handoff.create_ticket_for_session.assert_awaited_once()


@pytest.mark.parametrize(
    "message",
    [
        "别转人工，我只想查订单 ORD1001",
        "气死我了，帮我查订单 ORD1001，不要转人工",
        "Please check order ORD1001, don't connect me to a real person",
    ],
)
async def test_mixed_lookup_survives_model_and_emotion_escalation(message):
    handoff = Mock(create_ticket_for_session=AsyncMock())
    detector = Mock()
    detector.detect_with_confidence = AsyncMock(return_value=IntentResult(Intent.HANDOFF, 1.0))
    chat = _chat(_PromptLLM(), intent_detector=detector, handoff_service=handoff)
    await _turn(chat, message, False)
    state = await _state(chat)
    assert state["intent"] == "query_order"
    assert state["tool_result"]["order_id"] == "ORD1001"
    handoff.create_ticket_for_session.assert_not_awaited()


async def test_agent_rejects_unadvertised_escalation_without_losing_the_lookup():
    handoff = Mock(create_ticket_for_session=AsyncMock())
    registry = create_default_tool_registry()
    registry.register(create_escalate_tool(handoff))
    batch = _tool_call_response("escalate_to_human", {})
    lookup = _tool_call_response("query_order_status", {"order_id": "ORD1001"}, "c2")
    assert batch.tool_calls and lookup.tool_calls
    batch.tool_calls.extend(lookup.tool_calls)
    llm = ScriptedLLM([batch, _final_response("已查询订单。")])
    chat = _chat(_PromptLLM(), agent_service=AgentService(llm, registry))
    await _turn(chat, "不用转人工，查询订单 ORD1001", False)
    assert "escalate_to_human" not in {t["function"]["name"] for t in llm.requests[0]["tools"]}
    assert "handoff_declined" in llm.requests[1]["messages"][-2].content
    assert "ORD1001" in llm.requests[1]["messages"][-1].content
    handoff.create_ticket_for_session.assert_not_awaited()


async def test_refund_threshold_is_not_an_optional_handoff():
    handoff = Mock(create_ticket_for_session=AsyncMock(return_value={"ticket_id": 19}))
    factory = NodeFactory(
        intent_detector=RuleBasedIntentDetector(),
        slot_filler=None,
        tool_registry=create_default_tool_registry(),
        retrieval_pipeline={},
        llm_service=None,
        handoff_service=handoff,
    )
    result = await factory.handle_handoff_node(
        {"handoff_reason": REASON_REFUND_THRESHOLD, "handoff_declined": True, "message": "退款"}
    )
    assert result["handoff_ticket_id"] == 19
    assert "人工审核" in result["response"]
