"""Journeys through the real graph for condition markers the rule leg learned late."""

from typing import Any

import pytest

from app.services.intent.rule_based import RuleBasedIntentDetector
from app.tests.integration.test_multi_intent_queue import invoke, setup_graph

SLOT_COMPLETE_WRITES = [
    "万一 ORD1001 是坏的，退款 ORD1001，原因是损坏",
    "假设 ORD1001 坏了，退款 ORD1001，原因是损坏",
    "倘若 ORD1001 有瑕疵，退货 ORD1001，原因是瑕疵",
    "ORD1001 坏了的话，退货 ORD1001，原因是损坏",
    "订单 ORD1001 到货是坏的话，我要退款，原因是损坏",
    "东西没到的话就退款 ORD1001，原因是未收到",
    "万一坏了。退款 ORD1001，原因是损坏",
    "ORD1001 坏了的话。帮我退货 ORD1001，原因是损坏",
    "In case ORD1001 is damaged, refund order ORD1001 because defective",
    "In case it is damaged. Refund order ORD1001 because defective",
    "Unless it is necessary, refund order ORD1001 because damaged",
    "除非 ORD1001 坏了，退款 ORD1001，原因是损坏",
    "除非 ORD1001 坏了。退款 ORD1001，原因是损坏",
    "除非有必要，退款 ORD1001，原因是损坏",
    # A condition on policy or on the outcome holds the write back; only a
    # condition on the assistant's convenience is a softener.
    "If it is allowed. Refund order ORD1001 because damaged",
    "If it is allowed, return order ORD1001 because wrong size",
    "As long as it is permitted, refund order ORD1001 because damaged",
    "Provided that it is required, refund order ORD1001 because damaged",
    "If it works. Refund order ORD1001 because damaged",
    "If it makes sense. Refund order ORD1001 because damaged",
    "If that helps. Refund order ORD1001 because damaged",
    # An exclamation mark after the condition closes nothing; these forms
    # staged the write on the first turn.
    "万一 ORD1001 坏了！退款 ORD1001，原因是损坏",
    "ORD1001 坏了的话！退货 ORD1001，原因是损坏",
    "除非 ORD1001 坏了！退款 ORD1001，原因是损坏",
    "If ORD1001 is damaged! Refund order ORD1001 because damaged",
]


@pytest.mark.parametrize("query", SLOT_COMPLETE_WRITES)
async def test_new_condition_marker_offers_the_check_before_staging(query: str) -> None:
    # Most of these forms staged the write on the first turn; "yes" then ran it.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    assert not calls
    assert "verify" in result["response"] or "核实" in result["response"]
    # Only the read-only check runs, and only once the customer agrees to it.
    result = await invoke(graph, "yes")
    assert [(name, args.get("order_id")) for name, args in calls] == [("query_order", "ORD1001")]
    assert not result.get("pending_confirmation")


async def test_incomplete_conditional_write_is_not_asked_for_its_reason_first() -> None:
    # It asked for the reason on the first turn and staged the return on the next.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "ORD1001 坏了的话，帮我退货")
    assert not result.get("pending_slots")
    assert not result.get("pending_confirmation")
    assert not calls
    assert "核实" in result["response"]


@pytest.mark.parametrize(
    ("query", "order"),
    [
        ("如果 ORD1002 坏了，查一下 ORD1001 到哪了", "ORD1001"),
        ("除非 ORD1002 坏了，查一下 ORD1001 到哪了", "ORD1001"),
        ("ORD1002 坏了的话，查一下 ORD1001 到哪了", "ORD1001"),
        ("If ORD1002 is damaged, track order ORD1001", "ORD1001"),
        ("如果 ORD1001 坏了，ORD1002 坏了，查一下 ORD1003 到哪了", "ORD1003"),
        # No punctuation between the condition and its request.
        ("万一 ORD1002 坏了的话查一下 ORD1001 到哪了", "ORD1001"),
        ("In case order ORD1002 is damaged track order ORD1001", "ORD1001"),
        # A second read behind a connector must not take over the first.
        ("如果 ORD1002 坏了，查一下 ORD1001 到哪了，同时查一下 ORD1003 到哪了", "ORD1001"),
        (
            "If order ORD1002 is damaged, track order ORD1001, and also track order ORD1003",
            "ORD1001",
        ),
        # The condition repeats its marker in a later clause.
        ("如果 ORD1002 坏了，要是 ORD1003 也坏了，查一下 ORD1001 到哪了", "ORD1001"),
        # An exclamation mark stands between the condition and the read.
        ("如果 ORD1002 坏了！查一下 ORD1001 到哪了", "ORD1001"),
    ],
)
async def test_conditional_read_tracks_the_order_it_asks_about(query: str, order: str) -> None:
    # The Chinese forms tracked an order of the condition instead. Without a
    # clause boundary, or with a third clause, they also tracked an order
    # nobody asked about.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", order)]
    assert not result.get("pending_confirmation")


SOFTENER_LEAD_INS = [
    (
        "如果方便的话。帮我退款 ORD1001，原因是损坏",
        "refund",
        {"order_id": "ORD1001", "reason": "损坏"},
    ),
    ("如果需要。帮我退款 ORD1001，原因是损坏", "refund", {"order_id": "ORD1001", "reason": "损坏"}),
    (
        "如果方便的话，帮我退款 ORD1001，原因是损坏",
        "refund",
        {"order_id": "ORD1001", "reason": "损坏"},
    ),
    (
        "如果你方便的话，帮我退货 ORD1001，原因是尺寸不合适",
        "return",
        {"order_id": "ORD1001", "reason": "尺寸不合适"},
    ),
    (
        "If needed. Refund order ORD1001 because damaged",
        "refund",
        {"order_id": "ORD1001", "reason": "damaged"},
    ),
    (
        "If possible. Refund order ORD1001 because damaged",
        "refund",
        {"order_id": "ORD1001", "reason": "damaged"},
    ),
    (
        "If possible, refund order ORD1001 because defective",
        "refund",
        {"order_id": "ORD1001", "reason": "defective"},
    ),
    (
        "In case you have time. Refund order ORD1001 because damaged",
        "refund",
        {"order_id": "ORD1001", "reason": "damaged"},
    ),
    (
        "If you can, refund order ORD1001 because damaged",
        "refund",
        {"order_id": "ORD1001", "reason": "damaged"},
    ),
    (
        "If it is convenient, refund order ORD1001 because damaged",
        "refund",
        {"order_id": "ORD1001", "reason": "damaged"},
    ),
    (
        "If it is okay. Refund order ORD1001 because damaged",
        "refund",
        {"order_id": "ORD1001", "reason": "damaged"},
    ),
    (
        "If there is a way, refund order ORD1001 because damaged",
        "refund",
        {"order_id": "ORD1001", "reason": "damaged"},
    ),
]


@pytest.mark.parametrize(("query", "intent", "args"), SOFTENER_LEAD_INS)
async def test_softener_clause_does_not_hold_the_request_back(
    query: str, intent: str, args: dict[str, str]
) -> None:
    # The softener was taken for a condition that still waits for its
    # request. The write was then never staged; only a status check was offered.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, query)
    assert (staged.get("pending_confirmation") or {}).get("intent") == intent
    assert (staged.get("pending_confirmation") or {}).get("args") == args
    assert not staged.get("admission_clarify")
    assert not calls
    done = await invoke(graph, "yes")
    assert [(name, item["order_id"], item["reason"]) for name, item in calls] == [
        (intent, args["order_id"], args["reason"])
    ]
    assert not done["pending_confirmation"]


def _staged(result: dict[str, Any]) -> tuple[object, object]:
    pending = result.get("pending_confirmation") or {}
    return (pending.get("intent"), (pending.get("args") or {}).get("order_id"))


@pytest.mark.parametrize(
    ("query", "first", "second"),
    [
        (
            "退款 ORD1001，原因是损坏，可以的话，帮我退货 ORD1002，原因是尺寸不合适",
            ("refund", "ORD1001"),
            ("return", "ORD1002"),
        ),
        (
            "退货 ORD1002，原因是尺寸不合适，可以的话，退款 ORD1001，原因是损坏",
            ("return", "ORD1002"),
            ("refund", "ORD1001"),
        ),
        (
            "退款 ORD1001，原因是损坏，如果需要，退货 ORD1002，原因是尺寸不合适",
            ("refund", "ORD1001"),
            ("return", "ORD1002"),
        ),
    ],
)
async def test_two_writes_around_a_softener_keep_their_intents(
    query: str, first: tuple[str, str], second: tuple[str, str]
) -> None:
    # The softener joined both requests into one frame per order, each with the
    # first request's intent: a refund of ORD1001 became a return of ORD1002.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert not calls
    assert _staged(result) == first
    assert not result.get("admission_clarify")
    done = await invoke(graph, "yes")
    assert [(name, item["order_id"]) for name, item in calls] == [first]
    assert _staged(done) == second


@pytest.mark.parametrize(
    "query",
    [
        "查一下 ORD1001 到哪了，可以的话，帮我退货 ORD1002，原因是尺寸不合适",
        "查一下 ORD1001 到哪了，如果方便的话。帮我退货 ORD1002，原因是尺寸不合适",
        "Track order ORD1001, if needed. Return order ORD1002 because wrong size",
        "Track order ORD1001, if possible, return order ORD1002 because wrong size",
    ],
)
async def test_read_before_a_softener_does_not_swallow_the_write_after_it(query: str) -> None:
    # One span with two orders: two tracking calls, and the return was gone.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert [(name, item["order_id"]) for name, item in calls] == [("track_shipping", "ORD1001")]
    assert _staged(result) == ("return", "ORD1002")
    assert not result.get("admission_clarify")
    done = await invoke(graph, "yes")
    assert [(name, item["order_id"]) for name, item in calls] == [
        ("track_shipping", "ORD1001"),
        ("return", "ORD1002"),
    ]
    assert _staged(done) == (None, None)


async def test_unless_keeps_the_orders_of_its_condition_and_request_apart() -> None:
    # The condition's order became a refund target of its own. The refund of
    # ORD1002 was staged first and ran after "yes"; nobody asked for it.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "除非 ORD1002 坏了，退款 ORD1001，原因是损坏")
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    assert not calls
    assert "核实" in result["response"]
    # As for every conditional write, the check reads the condition's order.
    result = await invoke(graph, "yes")
    assert [(name, args.get("order_id")) for name, args in calls] == [("query_order", "ORD1002")]
    assert not result.get("pending_confirmation")


async def test_unless_read_tracks_the_order_it_asks_about() -> None:
    # It tracked both orders: the condition's too.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "除非 ORD1001 坏了，查一下 ORD1002 到哪了")
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", "ORD1002")]
    assert not result.get("pending_confirmation")


async def test_stated_damage_stays_a_plain_request() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "ORD1001 坏了，帮我退货，原因是损坏")
    assert not result.get("admission_clarify")
    staged = (result.get("pending_confirmation") or {}).get("args") or {}
    assert staged.get("order_id") == "ORD1001"
    assert not calls
    result = await invoke(graph, "yes")
    assert [(name, args.get("order_id")) for name, args in calls] == [("return", "ORD1001")]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # A softener after the reason.
        ("退款 ORD1001，原因是损坏，如果方便的话", [("refund", "ORD1001", "损坏")]),
        ("Refund order ORD1001 because damaged, if possible", [("refund", "ORD1001", "damaged")]),
        (
            "退款 ORD1001，原因是损坏，可以的话，帮我退货 ORD1002，原因是尺寸不合适",
            [("refund", "ORD1001", "损坏"), ("return", "ORD1002", "尺寸不合适")],
        ),
        # The sentence terminator and the sentence after it.
        ("退款 ORD1001，原因是损坏。", [("refund", "ORD1001", "损坏")]),
        (
            "如果方便的话。帮我退款 ORD1001，原因是损坏。如果 ORD1002 坏了。退款 ORD1002，原因是损坏",
            [("refund", "ORD1001", "损坏")],
        ),
        (
            "If needed. Refund order ORD1001 because damaged. Return order ORD1002 because wrong size",
            [("refund", "ORD1001", "damaged"), ("return", "ORD1002", "wrong size")],
        ),
        # A reason of two clauses is stored whole.
        (
            "退款 ORD1001，原因是尺寸不合适，穿着不合身",
            [("refund", "ORD1001", "尺寸不合适，穿着不合身")],
        ),
    ],
)
async def test_staged_write_carries_the_reason_alone(
    query: str, expected: list[tuple[str, str, str]]
) -> None:
    # The reason kept the softener ("损坏，可以的话") and the terminator
    # ("损坏。"), and after them the next request up to its character cap.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert not result.get("admission_clarify")
    for intent, order, reason in expected:
        pending = result.get("pending_confirmation") or {}
        assert (pending.get("intent"), pending.get("args")) == (
            intent,
            {"order_id": order, "reason": reason},
        )
        assert not result.get("pending_slots")
        result = await invoke(graph, "yes")
        executed = calls[-1][1]
        assert calls[-1][0] == intent
        assert (executed.get("order_id"), executed.get("reason")) == (order, reason)
    assert not result["pending_confirmation"]
    assert len(calls) == len(expected)
