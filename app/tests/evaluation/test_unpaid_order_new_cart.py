"""Keep an unpaid order independent when a visitor starts a new cart."""

import pytest

from app.models.database.session import ChatSession
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    ShopHttp,
    _boot,
    _chat,
    _order,
    _quoted,
    _scope,
    _status,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


async def _new_cart_after_unpaid_order(shop: ShopHttp):
    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    old = await _order(shop, client, browser, quote)
    assert old["stage"] == "awaiting_payment"
    search = await _chat(
        client,
        browser,
        "展示有货耳机，先不付款",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "耳机"}},
    )
    shown = _ui(search.json())
    page = next(block for block in shown["blocks"] if block["type"] == "catalog")
    assert page["items"] and shown["purchase_id"] == old["purchase_id"]
    action = {
        "action": "preview_single",
        "message_id": search.json()["message_id"],
        "purchase_id": old["purchase_id"],
        "version": old["version"],
        "sku_id": page["items"][0]["sku_id"],
        "quantity": 1,
    }
    preview = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "试算这款",
            "shopping_action": action,
            "include_completion": True,
        },
    )
    fresh = _ui(preview.json())
    assert fresh["purchase_id"] != old["purchase_id"] and fresh["stage"] == "shopping"
    assert "仍待付款" in preview.json()["content"] and fresh["bundles"]
    bundle = {
        "action": "add_bundle",
        "purchase_id": fresh["purchase_id"],
        "version": fresh["version"],
        "message_id": preview.json()["message_id"],
        "bundle_index": 0,
    }
    added = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "加入购物车",
            "shopping_action": bundle,
            "include_completion": True,
        },
    )
    cart = _ui(added.json())
    assert cart["stage"] == "cart" and cart["purchase_id"] == fresh["purchase_id"]
    return browser, old, cart


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("state,text", [("awaiting_payment", "确认付款"), ("quoted", "确认")])
async def test_showing_an_older_payment_card_never_authorizes_another_order(
    shop, stream, state, text
):
    client = shop.browsers.first
    browser, old, cart = await _new_cart_after_unpaid_order(shop)
    quote = _ui((await _chat(client, browser, "结算")).json())
    if state == "awaiting_payment":
        await _order(shop, client, browser, quote)
    order_id = next(b["order_id"] for b in old["blocks"] if b["type"] == "payment")
    message = f"展示订单 {order_id} 的付款确认，不要实际付款"
    shown, _ = _turn_payload(await _chat(client, browser, message, stream=stream), stream=stream)
    assert _ui(shown)["approval"]["purchase_id"] == old["purchase_id"]
    _, reply = _turn_payload(await _chat(client, browser, text, stream=stream), stream=stream)
    assert "未下单或付款" in reply
    for purchase, expected in ((old, "awaiting_payment"), (cart, state)):
        assert (
            _ui((await _status(client, browser, purchase["purchase_id"])).json())["stage"]
            == expected
        )


async def test_browse_new_cart_and_pay_old_order_by_its_confirmation(shop):
    client = shop.browsers.first
    browser, old, fresh = await _new_cart_after_unpaid_order(shop)
    context = {
        "fields": {
            "goal": {"value": "办公显示器", "source": "explicit", "evidence": "办公显示器"},
            "budget": {"value": "1000元", "source": "explicit", "evidence": "1000元"},
        },
        "budget_minor": 100000,
    }
    async with shop.service.sessions() as db:
        session = await db.get(ChatSession, _scope(browser)["session_id"])
        session.session_metadata = {**(session.session_metadata or {}), "shopping_context": context}
        await db.commit()
    order_id = next(block["order_id"] for block in old["blocks"] if block["type"] == "payment")
    lookup = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": f"展示订单 {order_id} 的付款确认，不要实际付款",
            "include_completion": True,
        },
    )
    assert _ui(lookup.json())["purchase_id"] == old["purchase_id"]
    async with shop.service.sessions() as db:
        session = await db.get(ChatSession, _scope(browser)["session_id"])
        assert session.session_metadata["shopping_context"] == context
    restored = _ui((await _status(client, browser, old["purchase_id"])).json())
    assert restored["stage"] == "awaiting_payment" and restored["approval"] is not None
    for ambiguous in ("确认", "确认付款"):
        response = await _chat(client, browser, ambiguous, shop=shop)
        assert _ui(response.json())["purchase_id"] == fresh["purchase_id"]
        assert (
            _ui((await _status(client, browser, old["purchase_id"])).json())["stage"]
            == "awaiting_payment"
        )
    fields = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    card = {key: restored["approval"][key] for key in fields}
    rejected = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认支付",
            "approval_action": {**card, "quote_hash": "0" * 64},
            "include_completion": True,
        },
    )
    assert _ui(rejected.json())["stage"] == "awaiting_payment"
    assert _ui((await _status(client, browser, fresh["purchase_id"])).json())["stage"] == "cart"
    pay = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认支付",
            "approval_action": card,
            "include_completion": True,
        },
    )
    assert _ui(pay.json())["stage"] == "paid"
    assert _ui((await _status(client, browser, fresh["purchase_id"])).json())["stage"] == "cart"


async def test_view_named_unpaid_order_is_read_only_and_owner_scoped(shop):
    from app.services.commerce.conversation import explicit_payment_card_order

    client = shop.browsers.first
    browser = await _boot(client)
    old = await _order(shop, client, browser, await _quoted(shop, client, browser))
    order = next(block["order_id"] for block in old["blocks"] if block["type"] == "payment")
    message = f"我想处理之前的未付款订单 {order}，请先展示这笔订单的付款确认，不要实际付款。"
    for stream in (False, True):
        response = await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={**_scope(browser), "message": message, "include_completion": True},
        )
        payload, answer = _turn_payload(response, stream=stream)
        view = _ui(payload)
        assert view["purchase_id"] == old["purchase_id"] and view["stage"] == "awaiting_payment"
        assert view["approval"]["action"] == "confirm_payment"
        assert "没有执行付款" in answer
    assert (
        _ui((await _status(client, browser, old["purchase_id"])).json())["stage"]
        == "awaiting_payment"
    )
    other = shop.browsers.second
    foreign = await _boot(other)
    response = await other.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(foreign), "message": message, "include_completion": True},
    )
    assert response.json().get("ui") is None
    assert "未找到" in response.json()["content"]
    assert explicit_payment_card_order(f"不要展示订单 {order} 的付款确认") is None
    assert explicit_payment_card_order(f"取消订单 {order}") is None
    shop.clock.advance(901)
    expired = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(browser), "message": message, "include_completion": True},
    )
    assert expired.json().get("ui") is None
    assert "未找到" in expired.json()["content"]


async def test_failed_search_does_not_claim_out_of_stock(shop, monkeypatch):
    import json

    from app.services.llm.base import LLMResponse

    client = shop.browsers.first
    browser = await _boot(client)
    old = await _order(shop, client, browser, await _quoted(shop, client, browser))

    async def unavailable(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    calls = 0

    async def planner(messages, tools):
        nonlocal calls
        calls += 1
        if calls == 1:
            return LLMResponse(
                content="",
                model="test",
                tool_calls=[
                    {
                        "id": "search",
                        "name": "commerce_search_products",
                        "arguments": json.dumps({"query": "耳机"}),
                    }
                ],
            )
        return LLMResponse(content="该商品没有库存。", model="test")

    monkeypatch.setattr(shop.port, "search_products", unavailable)
    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    response = await _chat(client, browser, "继续选购耳机，先不付款", shop=shop)
    assert "没有库存" not in response.json()["content"]
    assert "商品查询暂时不可用" in response.json()["content"]
    assert (
        _ui((await _status(client, browser, old["purchase_id"])).json())["stage"]
        == "awaiting_payment"
    )


async def test_compare_items_with_unpaid_order_is_read_only(shop):
    client = shop.browsers.first
    browser = await _boot(client)
    old = await _order(shop, client, browser, await _quoted(shop, client, browser))
    search = await _chat(
        client,
        browser,
        "先不付款，比较耳机",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "耳机"}},
    )
    shown = _ui(search.json())
    page = next(block for block in shown["blocks"] if block["type"] == "catalog")
    skus = [item["sku_id"] for item in page["items"][:2]]
    shop.provider.plans.extend(
        [
            {
                "tool": "compare_products",
                "arguments": {"sku_ids": skus, "attribute_keys": ["color"]},
            },
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "比较这两款",
            "shopping_action": {
                "action": "compare_items",
                "message_id": search.json()["message_id"],
                "purchase_id": old["purchase_id"],
                "version": old["version"],
                "sku_ids": skus,
            },
            "include_completion": True,
        },
    )
    result = _ui(response.json())
    assert result["comparison"] is not None
    assert result["purchase_id"] == old["purchase_id"] and result["stage"] == "awaiting_payment"
    assert (await _status(client, browser, old["purchase_id"])).json()["ui"][
        "stage"
    ] == "awaiting_payment"
