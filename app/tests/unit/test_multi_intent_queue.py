"""Serial request queue invariants, independent of classifier implementation."""

from typing import Any

import pytest

from app.models.enums.intent import Intent
from app.services.dialogue.multi_intent import (
    bind_frame_order,
    discard_queue,
    enqueue_requests,
    inherited_order_id,
    pop_queued,
    pop_resumable_frame,
)
from app.services.dialogue.state import DialogueState
from app.services.intent.base import CoDetectedIntent, IntentDetection, IntentResult


def detection(
    primary: str = "query_order",
    query: str = "query order ORD1001",
    *others: tuple[str, str, float],
) -> IntentDetection:
    return IntentDetection(
        primary=IntentResult(Intent(primary), 0.9),
        primary_query=query,
        co_detected=[
            CoDetectedIntent(intent=Intent(intent), confidence=score, query=text)
            for intent, text, score in others
        ],
    )


def test_same_intent_requests_have_distinct_identity_and_fifo_queries() -> None:
    interrupted = {"intent": "refund", "filled_slots": {"order_id": "OLD"}}
    updates = enqueue_requests(
        {"message": "compound", "state_stack": [interrupted]},
        detection(
            "query_order",
            "query order ORD1001",
            ("query_order", "query order ORD1002", 0.1),
            ("query_order", "query order ORD1003", 0.99),
        ),
    )
    stack = updates["state_stack"]
    assert len({item["request_id"] for item in stack[1:]}) == 2
    first, remaining = pop_queued(stack)
    second, remaining = pop_queued(remaining)
    assert first is not None and second is not None
    assert [first["query"], second["query"]] == ["query order ORD1002", "query order ORD1003"]
    assert first["filled_slots"] == second["filled_slots"] == {}
    first["filled_slots"]["order_id"] = "changed"
    assert not second["filled_slots"]
    assert remaining == [interrupted]


def test_capacity_is_explicit_and_counts_requests_not_intent_kinds() -> None:
    updates = enqueue_requests(
        {"message": "compound"},
        detection(
            "faq",
            "first?",
            ("faq", "second?", 0.9),
            ("faq", "third?", 0.8),
            ("faq", "fourth?", 0.7),
        ),
    )
    assert len(updates["state_stack"]) == 2
    assert updates["multi_intent_overflow"] == ["fourth?"]


def test_queue_discard_preserves_interruption_stack() -> None:
    interrupted = {"intent": "refund"}
    assert discard_queue({"state_stack": [interrupted, {"queued_from": "multi_intent"}]}) == {
        "state_stack": [interrupted]
    }


def test_pop_resumable_frame_skips_queued_entries() -> None:
    interrupted = {"intent": "complaint", "filled_slots": {"order_id": "ORD1001"}}
    stack: list[dict[str, Any]] = [
        {"intent": "query_order", "queued_from": "multi_intent", "query": "q1"},
        interrupted,
        {"intent": "track_shipping", "queued_from": "multi_intent", "query": "q2"},
    ]
    frame, remaining = pop_resumable_frame(stack)
    assert frame is interrupted
    assert all(item.get("queued_from") == "multi_intent" for item in remaining)
    assert len(remaining) == 2


def test_pop_resumable_frame_never_consumes_queue_only_stack() -> None:
    stack = [
        {"intent": "query_order", "queued_from": "multi_intent", "query": "q1"},
        {"intent": "track_shipping", "queued_from": "multi_intent", "query": "q2"},
    ]
    frame, remaining = pop_resumable_frame(stack)
    assert frame is None
    assert remaining == stack


@pytest.mark.parametrize(
    "intent,span,original,expected",
    [
        # A pronoun resolves to the one order named elsewhere in the message.
        (
            "track_shipping",
            "just track it",
            "Do not refund order ORD1001; just track it",
            "ORD1001",
        ),
        (
            "query_order",
            "what is the status of that one",
            "I do not want a refund for ORD1001. what is the status of that one",
            "ORD1001",
        ),
        (
            "refund",
            "refund it because damaged",
            "I do not want to return ORD1001; refund it because damaged",
            "ORD1001",
        ),
        (
            "track_shipping",
            "what is its status",
            "Do not cancel order ORD1001; what is its status",
            "ORD1001",
        ),
        ("track_shipping", "查一下它到哪了", "不要退款 ORD1001，查一下它到哪了", "ORD1001"),
        ("query_order", "查一下这个订单", "先不退款 ORD1001，查一下这个订单", "ORD1001"),
        # The order named inside the request's own span always wins.
        (
            "track_shipping",
            "track it and ORD1002",
            "Do not refund ORD1001; track it and ORD1002",
            "",
        ),
        # Nothing in the request refers back, so the order is still asked about.
        ("track_shipping", "just track", "Do not refund order ORD1001; just track", ""),
        # Two named orders are ambiguous; a pronoun never picks one of them.
        (
            "track_shipping",
            "just track it",
            "Do not refund ORD1001 or ORD1002; just track it",
            "",
        ),
        # No order is named anywhere in the message.
        ("track_shipping", "just track it", "leave it; just track it", ""),
        # Only order-scoped tasks own a target.
        (
            "complaint",
            "file a complaint about it",
            "Do not refund ORD1001; file a complaint about it",
            "",
        ),
        # A plural pronoun names several targets and stays ambiguous.
        ("track_shipping", "track them", "Do not refund ORD1001; track them", ""),
        # The Chinese plural 它们 is ambiguous in the same way.
        ("track_shipping", "查一下它们到哪了", "不要退款 ORD1001，查一下它们到哪了", ""),
        # 其它 ("other") contains 它 but names no referent of its own.
        ("track_shipping", "查一下其它订单", "不要退款 ORD1001，查一下其它订单", ""),
        # A quoted pronoun is reported speech, not the customer's own reference.
        ("track_shipping", 'he wrote "track it"', 'Do not refund ORD1001; he wrote "track it"', ""),
        # A legacy single-span turn has no other clause to inherit from.
        ("refund", "refund it because damaged", "refund it because damaged", ""),
        # A pronoun refers back. An order named after it belongs to the
        # request that names it, so the refund's own order stays open.
        (
            "refund",
            "refund it because damaged",
            "refund it because damaged; also track order ORD1002",
            "",
        ),
        ("track_shipping", "查一下它到哪了", "查一下它到哪了，不要退款 ORD1001", ""),
        # An earlier clause's order is the antecedent, even when a later
        # request names another order.
        (
            "refund",
            "refund it because damaged",
            "Do not refund ORD1001; refund it because damaged; also track order ORD1002",
            "ORD1001",
        ),
        (
            "refund",
            "refund it because damaged",
            "track order ORD1002; refund it because damaged",
            "ORD1002",
        ),
        # 它俩 names several targets, and the 它 inside 吉它 ("guitar") is no
        # pronoun at all.
        ("track_shipping", "查一下它俩到哪了", "不要退款 ORD1001，查一下它俩到哪了", ""),
        ("return", "吉它坏了，退货", "不要退款 ORD1001，吉它坏了，退货", ""),
    ],
)
def test_pronominal_target_binds_only_the_single_order_named_before_it(
    intent: str, span: str, original: str, expected: str
) -> None:
    assert inherited_order_id(intent, span, original) == expected


def test_queued_request_keeps_the_resolved_target_of_its_pronoun() -> None:
    message = "refund order ORD1001 because damaged; then track it"
    updates = enqueue_requests(
        {"message": message},
        detection(
            "refund",
            "refund order ORD1001 because damaged",
            ("track_shipping", "then track it", 0.9),
        ),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["filled_slots"] == {"order_id": "ORD1001"}


def test_queued_request_without_a_resolvable_target_starts_empty() -> None:
    message = "Do not refund ORD1001 or ORD1002; track it, then track ORD1003"
    updates = enqueue_requests(
        {"message": message},
        detection("track_shipping", "track it", ("track_shipping", "then track ORD1003", 0.9)),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["filled_slots"] == {}


def test_queued_clarification_frame_carries_no_target() -> None:
    message = "query order ORD1002; and if it is damaged, refund it"
    updates = enqueue_requests(
        {"message": message},
        IntentDetection(
            primary=IntentResult(Intent.QUERY_ORDER, 0.9),
            primary_query="query order ORD1002",
            co_detected=[
                CoDetectedIntent(
                    intent=Intent.REFUND,
                    confidence=0.9,
                    query="and if it is damaged, refund it",
                    speech_act="conditional",
                )
            ],
        ),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["admission_verdict"] == "clarify_condition"
    assert queued["filled_slots"] == {}


def frame_state(detected: str, original: str) -> DialogueState:
    """State of a frame whose detection names ``detected`` (empty: no detection)."""
    return {
        "request_detection": {"intent": detected} if detected else {},
        "multi_intent_original_message": original,
    }


def test_slot_answer_borrowing_a_task_intent_inherits_nothing() -> None:
    original = "Do not refund ORD1001; it is the one that arrived broken"
    state = frame_state("unknown", original)
    span = "it is the one that arrived broken"
    assert bind_frame_order(state, "refund", span, {}) == {}


def test_detected_request_inherits_its_pronoun_through_the_frame() -> None:
    original = "Do not refund ORD1001; just track it"
    state = frame_state("track_shipping", original)
    assert bind_frame_order(state, "track_shipping", "just track it", {}) == {"order_id": "ORD1001"}


def test_dispatched_queue_frame_inherits_nothing_from_the_dispatch_turn() -> None:
    # The entry's target was settled when it was enqueued. The message of the
    # turn that dispatches it may name an order, but that order answers
    # another request.
    state = frame_state("", "ORD1005")
    span = "then refund it because damaged"
    assert bind_frame_order(state, "refund", span, {}) == {}


def test_order_named_only_by_a_later_request_is_not_inherited() -> None:
    # ORD1002 comes after the pronoun and belongs to the tracking request.
    # Taking it staged a refund confirmation for that request's order.
    original = "refund it because damaged; also track order ORD1002"
    state = frame_state("refund", original)
    assert bind_frame_order(state, "refund", "refund it because damaged", {}) == {}


def test_queued_pronoun_preceding_its_only_order_starts_empty() -> None:
    message = "refund it because damaged; track it, then query order ORD1002"
    updates = enqueue_requests(
        {"message": message},
        detection(
            "refund",
            "refund it because damaged",
            ("track_shipping", "track it", 0.9),
            ("query_order", "then query order ORD1002", 0.9),
        ),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["filled_slots"] == {}


def test_slot_the_frame_already_holds_wins_over_inheritance() -> None:
    original = "Do not refund ORD1001; refund it because damaged"
    state = frame_state("refund", original)
    held = {"order_id": "ORD1009", "reason": "damaged"}
    assert bind_frame_order(state, "refund", "refund it because damaged", dict(held)) == held
