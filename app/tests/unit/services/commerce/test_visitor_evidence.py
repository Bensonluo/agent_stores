"""Visitor policies, product facts and amounts must agree across channels."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.models.schemas.commerce import CatalogBlock, CommerceView
from app.services.commerce.bundles import build_bundle_options, checked_advice
from app.services.commerce.policy_applicability import policy_checks
from app.services.commerce.tools import planner_snapshot
from app.services.dialogue.multi_intent import aggregate_outputs
from app.services.dialogue.nodes import NodeFactory
from app.services.faq.visitor_policy import guest_sources
from app.services.llm.base import LLMResponse
from app.tests.unit.services.chat.test_mixed_policy_nodes import _service
from app.tests.unit.services.commerce.test_bundle_preview import item


def _view() -> CommerceView:
    return CommerceView(
        purchase_id="preview",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item("Alpha", 21200), item("Beta", 24000)])],
    )


@pytest.mark.parametrize("english", [True, False])
@pytest.mark.parametrize("distinguishable", [True, False])
def test_equal_price_options_explain_distinct_variants(
    english: bool, distinguishable: bool
) -> None:
    view = _view()
    variants = [
        item(sku, 21000).model_copy(
            update={"name": "Alpha", "attributes": {"series": "A", "Finish": finish}}
        )
        for sku, finish in [("A1", "Matte"), ("A2", "Gloss" if distinguishable else "Matte")]
    ]
    view.bundles = build_bundle_options(
        [*variants, item("Base", 3000)],
        [
            {
                "label": "Same title",
                "lines": [{"sku_id": sku, "quantity": 1}, {"sku_id": "Base", "quantity": 1}],
            }
            for sku in ("A1", "A2")
        ],
        budget_minor=25000,
        label_english=english,
    )
    advice = checked_advice("", view, english=english, built_bundles=True).split("\n\n")
    labels = ("Finish Matte", "Finish Gloss") if distinguishable else ("[A1]", "[A2]")
    for index, label in enumerate(labels):
        assert label in view.bundles[index].label and label in advice[index]
        assert "series" not in advice[index] and "Base × 1" in advice[index]
        assert "¥240" in advice[index] and "¥10" in advice[index]


@pytest.mark.parametrize("english", [True, False])
def test_price_prose_cannot_add_alternatives_or_mislabel_a_plan(english: bool) -> None:
    view = _view()
    block = view.blocks[0]
    assert isinstance(block, CatalogBlock)
    advice = checked_advice(
        "¥212 + ¥240 = 452 元, within ¥400", view, english=english, budget_minor=40000
    )
    assert "452" not in advice and "within" not in advice
    assert "Alpha" in advice and "Beta" in advice
    assert checked_advice("¥28 less", view, english=english) == "¥28 less"
    options = build_bundle_options(
        block.items,
        [
            {
                "label": "Unexpected accessory",
                "lines": [{"sku_id": "Alpha", "quantity": 2}, {"sku_id": "Beta", "quantity": 1}],
            }
        ],
        60000,
        include_cart_preview=True,
        label_english=english,
    )
    assert "Unexpected" not in options[0].label and "Alpha" in options[0].label
    view.bundles = options
    text = checked_advice("¥1", view, english=english, built_bundles=True)
    assert "¥664" in text and "Alpha × 2" in text and "Beta × 1" in text
    assert ("exceeds" if english else "超出预算") in text
    assert checked_advice("Question?", view, english=english) == "Question?"


@pytest.mark.parametrize(
    "english,request_label", [(False, "必须支持 7 天无理由退货"), (True, "7-day no-reason returns")]
)
def test_verified_merchant_terms_are_narrow_and_revision_bound(
    english: bool, request_label: str
) -> None:
    items = VirtualCatalog().search(query="相机", page_size=5).items
    external, refs = guest_sources([{"document_id": "demo_returns_policy_zh"}], english=english)
    assert not external
    source = refs["returns_policy"]
    assert {c.status for c in policy_checks(items, request_label, [source])} == {
        "met",
        "excluded",
        "unknown",
    }
    assert {
        c.status for c in policy_checks(items, request_label, [{**source, "version_id": "old"}])
    } == {"unknown"}
    assert {
        c.status for c in policy_checks(items, "拆封试用后也必须支持7天无理由退货", [source])
    } == {"unknown"}
    view = _view()
    view.blocks = [CatalogBlock(items=items)]
    assert "policy_evidence" not in str(planner_snapshot(view))
    assert "policy_evidence" in view.model_dump_json()


@pytest.mark.parametrize("source", ["demo_returns_policy_zh", "visitor_dev_returns_policy_en"])
async def test_guest_rag_scopes_existing_revisions_before_streaming(source: str) -> None:
    llm = SimpleNamespace(
        generate=AsyncMock(return_value=LLMResponse(content='["returns_policy"]', model="test"))
    )
    factory = getattr(_service(llm=llm).graph, "_policy_node_factory", None)
    assert isinstance(factory, NodeFactory)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    result = await factory.generate_response_node(
        {
            "message": "我该在哪里办理退货？",
            "retrieved_docs": [
                {"document_id": source, "content": "我的订单 → 申请售后，寄回商品"},
                {"document_id": "demo_shipping_delivery_zh", "content": "订单满 99 元包邮"},
            ],
            "retrieval_ran": True,
        },
        {"configurable": {"guest_support": True, "stream_queue": queue}},
    )
    answer = result["response"]
    assert "99" not in answer and "我的订单" not in answer and "申请整单退款" in answer
    assert len(result["citations"]) == 1
    ref = result["citations"][0]
    assert ref["faq_id"] == "guest_returns_policy" and ref["excerpt"] == answer
    assert queue.get_nowait() == answer and queue.empty()
    assert all("我的订单 →" not in m.content for m in llm.generate.await_args.args[0])
    unit = {
        "response": answer,
        "citations": [ref],
        "sources": [],
        "retrieved_docs": [],
        "retrieval_ran": True,
        "retrieval_degraded": False,
        "action_execution": {},
        "executed_tools": [],
    }
    assert aggregate_outputs([unit, unit])["response"] == answer
    action = {**unit, "executed_tools": ["order_status"]}
    assert aggregate_outputs([action, action])["response"].count("申请整单退款") == 2


def test_advice_rows_carry_their_prices_in_display_order() -> None:
    view = _view()
    block = view.blocks[0]
    assert isinstance(block, CatalogBlock)
    block.items = [
        item("A-1", 29900).model_copy(update={"name": "First Series A01 Product"}),
        item("B-2", 19900).model_copy(update={"name": "Other Series B02 Product"}),
    ]
    header = "| Model | Price |\n|---|---|\n"
    low = "| Other Series B02 | ¥199 |"
    high = "| First Series A01 | ¥299 |"
    advice = checked_advice(header + low + "\n" + high, view, english=True)
    assert advice == header + high + "\n" + low
    ranked = "| 序号 | 型号 | 单价 |\n|---|---|---|\n"
    for first, second in (("1", "2"), ("①", "②")):
        result = checked_advice(f"{ranked}| {first} {low}\n| {second} {high}", view, english=False)
        assert result == f"{ranked}| {first} {high}\n| {second} {low}"
    assert (
        checked_advice("1. B-2 ¥199\n2. A-1 ¥299", view, english=True) == "1. A-1 ¥299\n2. B-2 ¥199"
    )
    comparison = (
        "| Key | A-1 | B-2 |\n|---|---|---|\n| Price | ¥299 | ¥199 |\n| Colour | white | blue |"
    )
    assert checked_advice(comparison, view, english=True) == comparison
