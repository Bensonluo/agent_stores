"""Ordinary product searches and read-only advice must not share a selection."""

import pytest
from sqlalchemy import select

from app.models.database.commerce import (
    PurchaseAction,
    PurchaseConfirmation,
    PurchaseOperation,
    PurchaseSession,
)
from app.tests.e2e.basket_eval import clean
from app.tests.e2e.purpose_eval import CASES, OFFERS, script, store
from app.tests.evaluation.test_guest_commerce_flow import _chat


async def _turn(shop, text, plan):
    shop.llm.plans = [plan, None]
    response = await _chat(shop.client, shop.browser, text)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["content"].strip()
    return payload.get("ui") or {}


def _items(ui):
    return [
        item
        for block in ui.get("blocks", [])
        if block["type"] == "catalog"
        for item in block["items"]
    ]


def _search(query):
    return {"tool": "search_products", "arguments": {"query": query}}


async def _desk(shop):
    desk = CASES["desk"]
    ui = await _turn(shop, desk.text, script(desk))
    assert ui["suggestion_only"] and not ui["purchase_id"]
    assert {x["category_id"] for x in _items(ui)} == {"keyboard", "mouse"}


async def _purchase_state(shop):
    # Ordinary browsing already created a purchase. Compare that specific state
    # and check the separate provider DB for cart lines, quotes, orders and payments.
    assert await shop.core.database.read(clean)
    async with shop.sessions() as db:
        return [
            (await db.execute(select(table.__table__).order_by(table.id))).all()
            for table in (PurchaseSession, PurchaseOperation, PurchaseAction, PurchaseConfirmation)
        ]


@pytest.mark.parametrize(
    "follow_up",
    ["我要第一款两件", "确认", "就这个", "按你推荐的买吧", "都买了吧", "Go ahead", "随你定吧"],
)
async def test_advice_cannot_reactivate_an_earlier_product_page(tmp_path, follow_up):
    async with store(False, tmp_path, OFFERS) as shop:
        previous = await _turn(shop, "看看澄远行李箱", _search("澄远 行李箱"))
        luggage = _items(previous)[0]
        assert luggage["category_id"] == "luggage" and luggage["available_quantity"] >= 2
        before = await _purchase_state(shop)
        assert before[0]
        await _desk(shop)
        assert await _purchase_state(shop) == before

        # Even a well-formed model write against a still-current purchase version
        # must not treat a reference to the suggestion as a choice of luggage.
        attempted = {
            "tool": "update_cart_lines",
            "arguments": {
                "expected_version": previous["version"],
                "lines": [{"sku_id": luggage["sku_id"], "quantity": 2}],
            },
        }
        ui = await _turn(shop, follow_up, attempted)
        assert await _purchase_state(shop) == before
        assert ui.get("suggestion_only") and not ui.get("purchase_id")
        assert not ui.get("approval") and ui.get("stage") in (None, "shopping")
        assert luggage["sku_id"] not in {item["sku_id"] for item in _items(ui)}


@pytest.mark.parametrize(
    ("after_advice", "text", "query", "category"),
    [
        (False, "帮我找办公用的键盘，预算200元", "机械键盘", "keyboard"),
        (True, "换个话题，给我找个澄远行李箱，预算200元。", "澄远 行李箱", "luggage"),
    ],
)
async def test_concrete_single_item_search_stays_in_catalog(
    tmp_path, after_advice, text, query, category
):
    async with store(False, tmp_path, OFFERS) as shop:
        if after_advice:
            await _desk(shop)
        lookup = _search(query)
        lookup["arguments"]["max_price"] = 200
        ui = await _turn(shop, text, lookup)
        assert not ui.get("suggestion_only") and not ui.get("bundles")
        assert {item["category_id"] for item in _items(ui)} == {category}
        assert max(item["unit_price_minor"] for item in _items(ui)) <= 20000
        assert await shop.core.database.read(clean)
