"""Condition markers beyond 如果/要是/if, and the order a conditional read asks about.

Chinese often states a condition without a conjunction: a postposed 的话
("ORD1001 坏了的话"), 万一, 假设, 倘若. English has "in case". A marker the
rule leg did not know turned "ORD1001 坏了的话，退货 …" into an unconditional
return. A condition and its request can also name a different order each;
the read then asks about the request's order, not the condition's.
"""

import re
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
    # Unless states a condition; only if and its synonyms can soften a request.
    ("Unless it is necessary, refund order ORD1001 because damaged", Intent.REFUND),
    # 除非 is "unless". It states a condition behind a comma or a sentence
    # end, names no softener, and keeps its order out of the request.
    ("除非 ORD1001 坏了，退款 ORD1001，原因是损坏", Intent.REFUND),
    ("除非 ORD1001 坏了。退款 ORD1001，原因是损坏", Intent.REFUND),
    ("除非有必要，退款 ORD1001，原因是损坏", Intent.REFUND),
    ("除非需要，退款 ORD1001，原因是损坏", Intent.REFUND),
    ("除非 ORD1002 坏了，退款 ORD1001，原因是损坏", Intent.REFUND),
    ("除非 ORD1001 坏了，查一下 ORD1002 到哪了", Intent.TRACK_SHIPPING),
    # An exclamation mark closes nothing: as behind a full stop, the
    # condition keeps the request after it.
    ("万一 ORD1001 坏了！退款 ORD1001，原因是损坏", Intent.REFUND),
    ("ORD1001 坏了的话！退货 ORD1001，原因是损坏", Intent.RETURN),
    ("除非 ORD1001 坏了！退款 ORD1001，原因是损坏", Intent.REFUND),
    ("If ORD1001 is damaged! Refund order ORD1001 because damaged", Intent.REFUND),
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
    ("query", "expected"),
    [
        # 的话 marks a topic here, not a condition: the question stays a
        # question and the request behind the topic is a plain frame.
        ("退货的话需要什么条件？", (Intent.FAQ, "informational")),
        ("退款的话多久到账？", (Intent.FAQ, "informational")),
        ("ORD1001 的话帮我查一下物流", (Intent.TRACK_SHIPPING, "action")),
        # A wish and a deferred write are no request either: nothing executes.
        ("发票的话一起寄过来", (Intent.UNKNOWN, "action")),
        ("如果明天还没到，先不退款，再说", (Intent.UNKNOWN, "action")),
        # 可以的话 / 能的话 soften a request ("if possible").
        ("可以的话帮我加急发货", (Intent.TRACK_SHIPPING, "action")),
        ("能的话帮我加急发货", (Intent.TRACK_SHIPPING, "action")),
        ("要是能早点到就好了。退款 ORD1001，原因是到货太慢", (Intent.REFUND, "action")),
        # An exclamation mark makes no condition of a complaint or a wish.
        ("太糟糕了！退款 ORD1001，原因是损坏", (Intent.REFUND, "action")),
        ("要是能早点到就好了！退款 ORD1001，原因是到货太慢", (Intent.REFUND, "action")),
    ],
)
async def test_topic_clause_is_not_a_condition(query: str, expected: tuple[Intent, str]) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert (result.primary.intent, result.speech_act) == expected
    assert result.co_detected == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("如果方便的话。帮我退款 ORD1001，原因是损坏", Intent.REFUND),
        ("如果需要的话。退款 ORD1001，原因是损坏", Intent.REFUND),
        ("如果你方便的话，帮我退货 ORD1001，原因是尺寸不合适", Intent.RETURN),
        # 的话 alone marks the clause: no marker opens it.
        ("方便的话。帮我退款 ORD1001，原因是损坏", Intent.REFUND),
        ("可以的话，帮我退款 ORD1001，原因是损坏", Intent.REFUND),
        ("有空的话。帮我退货 ORD1001，原因是尺寸不合适", Intent.RETURN),
        ("If needed. Refund order ORD1001 because damaged", Intent.REFUND),
        ("In case you have time. Refund order ORD1001 because damaged", Intent.REFUND),
        # The softener behind a comma: the request after it stands on its own.
        ("If possible, refund order ORD1001 because defective", Intent.REFUND),
        ("If you can, refund order ORD1001 because damaged", Intent.REFUND),
    ],
)
async def test_softener_clause_is_a_lead_in_of_its_request(query: str, expected: Intent) -> None:
    # The softener was taken for a condition that still waits for its
    # request, so the whole message became one conditional frame.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is expected
    assert result.speech_act == "action"
    assert result.co_detected == []


SOFTENER_BETWEEN_REQUESTS = [
    (
        "查一下 ORD1001 到哪了，可以的话，帮我退货 ORD1002，原因是尺寸不合适",
        [Intent.TRACK_SHIPPING, Intent.RETURN],
    ),
    (
        "查一下 ORD1001 到哪了，如果方便的话。帮我退货 ORD1002，原因是尺寸不合适",
        [Intent.TRACK_SHIPPING, Intent.RETURN],
    ),
    (
        "查一下 ORD1001 到哪了，如果方便的话，帮我退货 ORD1002，原因是尺寸不合适",
        [Intent.TRACK_SHIPPING, Intent.RETURN],
    ),
    (
        "退款 ORD1001，原因是损坏，可以的话，帮我退货 ORD1002，原因是尺寸不合适",
        [Intent.REFUND, Intent.RETURN],
    ),
    (
        "退货 ORD1002，原因是尺寸不合适，可以的话，退款 ORD1001，原因是损坏",
        [Intent.RETURN, Intent.REFUND],
    ),
    (
        "退款 ORD1001，原因是损坏，如果需要，退货 ORD1002，原因是尺寸不合适",
        [Intent.REFUND, Intent.RETURN],
    ),
    (
        "Track order ORD1001, if needed. Return order ORD1002 because wrong size",
        [Intent.TRACK_SHIPPING, Intent.RETURN],
    ),
    (
        "Track order ORD1001, if possible, return order ORD1002 because wrong size",
        [Intent.TRACK_SHIPPING, Intent.RETURN],
    ),
]


@pytest.mark.parametrize(("query", "expected"), SOFTENER_BETWEEN_REQUESTS)
async def test_softener_between_two_requests_joins_neither(
    query: str, expected: list[Intent]
) -> None:
    # The clause softens the request after it. The request before it keeps its
    # own frame: merged into one span, both orders received that span's first
    # intent, so one request replaced the other.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert [result.primary.intent, *(item.intent for item in result.co_detected)] == expected
    assert result.speech_act == "action"
    assert [item.speech_act for item in result.co_detected] == ["action"]
    # Each frame keeps the order of its own request.
    orders = re.findall(r"ORD\d+", query)
    assert orders[0] in result.primary_query
    assert orders[1] in result.co_detected[0].query


async def test_stated_damage_is_not_a_condition() -> None:
    # A statement of damage is no condition: the write behind it is a plain
    # request with its slots, not a frame that waits for a status check.
    query = "ORD1001 坏了，帮我退货，原因是损坏"
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.RETURN
    assert result.speech_act == "action"
    assert result.co_detected == []


async def test_stated_damage_in_its_own_sentence_is_not_a_condition() -> None:
    result = await RuleBasedIntentDetector().detect_multi(
        "I received a damaged ORD1001. Return order ORD1001 because damaged"
    )
    assert result.primary.intent is Intent.RETURN
    assert result.speech_act == "action"
    assert result.co_detected == []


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
        # A later clause of the condition repeats the marker or closes with
        # 的话. It still belongs to the condition.
        ("如果 ORD1002 坏了，要是 ORD1003 也坏了，查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        ("如果 ORD1002 坏了，ORD1003 也坏了的话，查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        # No later clause holds a request and an order together: the half
        # stays whole, since its first clause names the requested order.
        (
            "如果 ORD1002 坏了，我上周收到的 ORD1001，帮我退货",
            "我上周收到的 ORD1001，帮我退货",
        ),
        # One order, or none: the whole span is the request.
        ("如果 ORD1001 坏了，查一下 ORD1001 到哪了", "如果 ORD1001 坏了，查一下 ORD1001 到哪了"),
        ("如果坏了，查一下 ORD1001 到哪了", "如果坏了，查一下 ORD1001 到哪了"),
        # No punctuation separates the condition from its request: the
        # postposed closer 的话 or the request's own cue does.
        ("万一 ORD1002 坏了的话查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        ("如果 ORD1002 坏了查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        ("In case order ORD1002 is damaged track order ORD1001", "track order ORD1001"),
        # A clause behind a connector is another request. The first clause
        # of the request half is bound, not a later one.
        (
            "如果 ORD1002 坏了，查一下 ORD1001 到哪了，同时查一下 ORD1003 到哪了",
            "查一下 ORD1001 到哪了",
        ),
        (
            "If order ORD1002 is damaged, track order ORD1001, and also track order ORD1003",
            "track order ORD1001",
        ),
        # The request names no order of its own: the whole span is the request.
        ("In case ORD1002 is damaged, track it", "In case ORD1002 is damaged, track it"),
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
