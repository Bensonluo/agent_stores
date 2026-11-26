"""Journeys through the real graph for condition markers the rule leg learned late."""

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
        ("ORD1002 坏了的话，查一下 ORD1001 到哪了", "ORD1001"),
        ("If ORD1002 is damaged, track order ORD1001", "ORD1001"),
        ("如果 ORD1001 坏了，ORD1002 坏了，查一下 ORD1003 到哪了", "ORD1003"),
    ],
)
async def test_conditional_read_tracks_the_order_it_asks_about(query: str, order: str) -> None:
    # The Chinese forms tracked an order of the condition instead.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", order)]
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
