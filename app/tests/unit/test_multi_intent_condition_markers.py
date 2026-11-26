"""Condition markers beyond 如果/要是/if, and the order a conditional read asks about.

Chinese often states a condition without a conjunction: a postposed 的话
("ORD1001 坏了的话"), 万一, 假设, 倘若. English has "in case". A marker the
rule leg did not know turned "ORD1001 坏了的话，退货 …" into an unconditional
return. A condition and its request can also name a different order each;
the read then asks about the request's order, not the condition's.
"""

from typing import Any

import pytest

from app.models.enums.intent import Intent
from app.services.dialogue.multi_intent import bind_frame_order, enqueue_requests
from app.services.dialogue.state import DialogueState
from app.services.intent.multi_intent import conditional_request_clause
from app.services.intent.rule_based import RuleBasedIntentDetector

CONDITIONAL = [
    ("万一 ORD1001 是坏的，帮我退货", Intent.RETURN),
    ("万一 ORD1001 是坏的并且退款 ORD1001，原因是损坏", Intent.REFUND),
    ("万一 ORD1001 到货是坏的，退款 ORD1001，原因是损坏", Intent.REFUND),
    ("假设 ORD1001 坏了，退款 ORD1001，原因是损坏", Intent.REFUND),
    ("倘若 ORD1001 有瑕疵，退货 ORD1001，原因是瑕疵", Intent.RETURN),
    ("ORD1001 坏了的话，帮我退货", Intent.RETURN),
    ("ORD1001 坏了的话，退货 ORD1001，原因是损坏", Intent.RETURN),
    ("订单 ORD1001 到货是坏的话，我要退款，原因是损坏", Intent.REFUND),
    ("东西没到的话就退款 ORD1001，原因是未收到", Intent.REFUND),
    ("东西没收到的话能退款吗", Intent.REFUND),
    ("尺寸不合适的话可以换货吗", Intent.RETURN),
    ("发错的话帮我换货 ORD1001", Intent.RETURN),
    ("In case ORD1001 is damaged, refund order ORD1001 because defective", Intent.REFUND),
    ("In case it arrives damaged, return order ORD1001 because damaged", Intent.RETURN),
    # The request may open after a sentence end.
    ("万一坏了。退款 ORD1001，原因是损坏", Intent.REFUND),
    ("ORD1001 坏了的话。帮我退货 ORD1001，原因是损坏", Intent.RETURN),
    ("In case it is damaged. Refund order ORD1001 because defective", Intent.REFUND),
]


@pytest.mark.parametrize(("query", "expected"), CONDITIONAL)
async def test_new_condition_markers_keep_the_request_conditional(
    query: str, expected: Intent
) -> None:
    # One frame: the condition owns its request, whatever separates the two.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is expected
    assert result.speech_act == "conditional"
    assert result.co_detected == []
    assert not result.primary_query


@pytest.mark.parametrize(
    "query",
    [
        # 的话 marks a topic here, not a condition.
        "退货的话需要什么条件？",
        "退款的话多久到账？",
        "ORD1001 的话帮我查一下物流",
        "发票的话一起寄过来",
        # 可以的话 / 能的话 soften a request ("if possible").
        "可以的话帮我加急发货",
        "能的话帮我加急发货",
        "要是能早点到就好了。退款 ORD1001，原因是到货太慢",
        "如果明天还没到，先不退款，再说",
    ],
)
async def test_topic_and_softener_are_not_conditions(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.speech_act != "conditional"
    assert all(item.speech_act != "conditional" for item in result.co_detected)


@pytest.mark.parametrize(
    "query",
    [
        "ORD1001 坏了，帮我退货，原因是损坏",
        "I received a damaged ORD1001. Return order ORD1001 because damaged",
    ],
)
async def test_stated_damage_is_not_a_condition(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.speech_act != "conditional"
    assert all(item.speech_act != "conditional" for item in result.co_detected)


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        # The condition comes first.
        ("如果 ORD1002 坏了，查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        ("ORD1002 坏了的话，查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        ("If ORD1002 is damaged, track order ORD1001", "track order ORD1001"),
        # The request comes first and the condition follows it.
        ("退款 ORD1001，如果 ORD1002 坏了的话", "退款 ORD1001"),
        # The condition holds several clauses; the one after the first
        # boundary continues it.
        ("如果 ORD1001 坏了，ORD1002 坏了，查一下 ORD1003 到哪了", "查一下 ORD1003 到哪了"),
        ("如果 ORD1001 坏了，ORD1002 也坏了，查一下 ORD1003 到哪了", "查一下 ORD1003 到哪了"),
        (
            "If ORD1001 is damaged, ORD1002 is also damaged, track order ORD1003",
            "track order ORD1003",
        ),
        # No later clause holds a request and an order together: the half
        # stays whole, since its first clause names the requested order.
        (
            "如果 ORD1002 坏了，我上周收到的 ORD1001，帮我退货",
            "我上周收到的 ORD1001，帮我退货",
        ),
        # One order, or none: the whole span is the request.
        ("如果 ORD1001 坏了，查一下 ORD1001 到哪了", "如果 ORD1001 坏了，查一下 ORD1001 到哪了"),
        ("如果坏了，查一下 ORD1001 到哪了", "如果坏了，查一下 ORD1001 到哪了"),
        # No condition marker at all.
        ("ORD1002 坏了，帮我退货 ORD1001", "ORD1002 坏了，帮我退货 ORD1001"),
    ],
)
def test_conditional_request_clause(span: str, expected: str) -> None:
    assert conditional_request_clause(span) == expected


def _frame(intent: str, span: str, speech_act: str) -> DialogueState:
    return {
        "request_detection": {"intent": intent, "speech_act": speech_act},
        "multi_intent_original_message": span,
    }


def test_conditional_read_binds_to_the_order_of_its_request() -> None:
    span = "如果 ORD1002 坏了，查一下 ORD1001 到哪了"
    state = _frame("track_shipping", span, "conditional")
    # Slot extraction took the condition's order.
    assert bind_frame_order(state, "track_shipping", span, {"order_id": "ORD1002"}) == {
        "order_id": "ORD1001"
    }


def test_conditional_read_binds_before_the_slot_pipeline_has_run() -> None:
    # The agent lane binds without prior slots; the order travels in its note.
    span = "ORD1002 坏了的话，查一下 ORD1001 到哪了"
    state = _frame("track_shipping", span, "conditional")
    assert bind_frame_order(state, "track_shipping", span, {}) == {"order_id": "ORD1001"}


def test_read_skips_the_clauses_that_continue_the_condition() -> None:
    # Both earlier orders belong to the condition; nobody asks about them.
    span = "如果 ORD1001 坏了，ORD1002 坏了，查一下 ORD1003 到哪了"
    state = _frame("track_shipping", span, "conditional")
    assert bind_frame_order(state, "track_shipping", span, {"order_id": "ORD1001"}) == {
        "order_id": "ORD1003"
    }


def test_read_without_a_conditional_verdict_keeps_its_order() -> None:
    # The clause rule follows the detector's verdict, not the wording alone.
    span = "如果 ORD1002 坏了，查一下 ORD1001 到哪了"
    state = _frame("track_shipping", span, "action")
    assert bind_frame_order(state, "track_shipping", span, {"order_id": "ORD1002"}) == {
        "order_id": "ORD1002"
    }


def test_conditional_write_keeps_the_slots_of_its_condition() -> None:
    # A write waits for the check of its condition; nothing of it runs now.
    span = "如果 ORD1002 坏了，退货 ORD1001，原因是损坏"
    state = _frame("return", span, "conditional")
    slots = {"order_id": "ORD1002", "reason": "损坏"}
    assert bind_frame_order(state, "return", span, slots) == slots


def test_queued_conditional_read_keeps_the_order_it_asks_about() -> None:
    # A queue entry is dispatched on a later turn, without a fresh detection.
    message = "退款 ORD1001，原因是损坏；如果 ORD1002 坏了，查一下 ORD1003 到哪了"
    span = "如果 ORD1002 坏了，查一下 ORD1003 到哪了"
    detection: dict[str, Any] = {
        "intent": "refund",
        "confidence": 0.9,
        "primary_query": "退款 ORD1001，原因是损坏",
        "speech_act": "action",
        "entity_index": 0,
        "degraded": False,
        "co_detected": [
            {
                "intent": "track_shipping",
                "confidence": 0.9,
                "query": span,
                "speech_act": "conditional",
                "entity_index": 0,
            }
        ],
    }
    updates = enqueue_requests({"message": message}, detection)
    assert updates["state_stack"][-1]["filled_slots"] == {"order_id": "ORD1003"}
