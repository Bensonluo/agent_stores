"""Shopping requests can't mutate carts until the visitor chooses an item."""

from typing import Any

import pytest
from sqlalchemy import select

from app.models.database.session import ChatSession
from app.tests.evaluation.test_guest_commerce_flow import (
    _boot,
    _chat,
    _operations,
    _scope,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool", ["update_cart_lines", "edit_cart"])
async def test_unselected_search_result_and_preference_revision_leave_cart_unchanged(
    shop, stream, tool
):
    client = shop.browsers.first
    browser = await _boot(client)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
        )
    purchase = await shop.service.start(owner)

    def write(sku: str, version: int) -> dict[str, Any]:
        args: dict[str, Any] = {"purchase_id": purchase.purchase_id, "expected_version": version}
        if tool == "edit_cart":
            args["edits"] = [{"operation": "add", "sku_id": sku, "quantity": 1}]
        else:
            args["lines"] = [{"sku_id": sku, "quantity": 1}]
        return {"tool": tool, "arguments": args}

    # A scripted planner searches and then mistakenly attempts to add a SKU.
    # It must still expose the genuine candidates even after a final status read.
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "键盘",
                    "group_by_model": False,
                    "attributes": {"layout": ["87键"]},
                },
            },
            write("KEY-02", purchase.version),
            {"tool": "purchase_status", "arguments": {"purchase_id": purchase.purchase_id}},
            None,
        ]
    )
    payload, text = _turn_payload(
        await _chat(
            client,
            browser,
            "给朋友买个键盘，87键就行，预算350元以内。",
            stream=stream,
        ),
        stream=stream,
    )
    first = _ui(payload)
    assert first["stage"] == "shopping"
    assert any(block["type"] == "catalog" and block["items"] for block in first["blocks"]), text
    assert "请选定商品" in text and await _operations(shop, "update_cart") == 0

    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "键盘",
                    "group_by_model": False,
                    "attributes": {"layout": ["68键"]},
                },
            },
            write("KEY-01", first["version"]),
            None,
        ]
    )
    payload, text = _turn_payload(
        await _chat(
            client,
            browser,
            "刚才规格改68键，还是350以内。",
            stream=stream,
        ),
        stream=stream,
    )
    revised = _ui(payload)
    assert revised["stage"] == "shopping" and await _operations(shop, "update_cart") == 0
    chosen = next(
        block["items"][0]
        for block in revised["blocks"]
        if block["type"] == "catalog" and block["items"]
    )
    shop.provider.plans.extend([write(chosen["sku_id"], revised["version"]), None])
    payload, _ = _turn_payload(
        await _chat(
            client,
            browser,
            "把第一款加购一件",
            stream=stream,
        ),
        stream=stream,
    )
    cart = _ui(payload)
    assert cart["stage"] == "cart" and await _operations(shop, "update_cart") == 1
    lines = next(block["cart"]["lines"] for block in cart["blocks"] if block["type"] == "cart")
    assert [(line["sku_id"], line["quantity"]) for line in lines] == [(chosen["sku_id"], 1)]
