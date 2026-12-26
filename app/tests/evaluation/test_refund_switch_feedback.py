"""HTTP coverage for switching between refund requests."""

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    ShopHttp,
    _boot,
    _chat,
    _operations,
    _order,
    _pay,
    _quoted,
    _scope,
    _status,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("english", [False, True])
@pytest.mark.parametrize("target", ["missing", "unpaid"])
async def test_unavailable_refund_switch_explains_previous_cancellation(
    shop: ShopHttp, stream: bool, english: bool, target: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    paid = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    url = "/api/v1/guest/chat" + ("/stream" if stream else "")

    async def request(purchase_id: str):
        return await client.post(
            url,
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "Request full-order refund" if english else "申请整单退款",
                "include_completion": True,
                "order_action": {"action": "request_full_refund", "purchase_id": purchase_id},
            },
        )

    _, initial = _turn_payload(await request(paid["purchase_id"]), stream=stream)
    assert ("confirm refund" in initial.lower()) if english else ("确认退款" in initial)
    if target == "unpaid":
        async with shop.browsers.case.maker() as db:
            owner = await db.scalar(
                select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
            )
            assert owner is not None
        target_id = (await shop.service.start(owner)).purchase_id
    else:
        target_id = str(uuid4())
    _, unavailable = _turn_payload(await request(target_id), stream=stream)
    if english:
        assert "unavailable" in unavailable.lower()
        assert "previous" in unavailable.lower() and "cancelled" in unavailable.lower()
    else:
        assert "无法申请" in unavailable
        assert "之前" in unavailable and "取消" in unavailable
    confirmed, confirmation = _turn_payload(
        await _chat(client, browser, "确认退款", stream=stream), stream=stream
    )
    assert "没有待确认" in confirmation
    assert await _operations(shop, "refund") == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_switch_refund_target_confirms_only_the_new_order(
    shop: ShopHttp, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    first = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        assert owner is not None
    start = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner, start.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=1)], start.version
    )
    quote = await shop.service.prepare_checkout(owner, cart.purchase_id, cart.version)
    order = await shop.service.commit_checkout(owner, quote.purchase_id, quote.version)
    second = await shop.service.mock_pay(owner, order.purchase_id, order.version)
    url = "/api/v1/guest/chat" + ("/stream" if stream else "")
    for purchase_id in (first["purchase_id"], second.purchase_id):
        response = await client.post(
            url,
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "申请整单退款",
                "include_completion": True,
                "order_action": {"action": "request_full_refund", "purchase_id": purchase_id},
            },
        )
        payload, content = _turn_payload(response, stream=stream)
        assert _ui(payload)["purchase_id"] == purchase_id and "确认退款" in content
    payload, _ = _turn_payload(
        await _chat(client, browser, "确认退款", stream=stream), stream=stream
    )
    assert _ui(payload)["purchase_id"] == second.purchase_id
    assert _ui(payload)["stage"] == "refunded"
    assert _ui((await _status(client, browser, first["purchase_id"])).json())["stage"] == "paid"
    assert await _operations(shop, "refund") == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_natural_language_order_switch_overrides_wrong_model_target(
    shop: ShopHttp, stream: bool, monkeypatch
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    first = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        assert owner is not None
    start = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner, start.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=1)], start.version
    )
    quote = await shop.service.prepare_checkout(owner, cart.purchase_id, cart.version)
    order = await shop.service.commit_checkout(owner, quote.purchase_id, quote.version)
    second = await shop.service.mock_pay(owner, order.purchase_id, order.version)
    first_order = next(b["order_id"] for b in first["blocks"] if b["type"] == "payment")
    second_order = next(b.order_id for b in second.blocks if b.type == "payment")

    async def full_refund_route(*args, **kwargs):
        return LLMResponse(
            content='{"route":"shopping","confidence":0.99,"refund_scope":"full"}', model="test"
        )

    monkeypatch.setattr(shop.provider, "generate", full_refund_route)
    for identifier in (first_order, second_order):
        response = await _chat(
            client,
            browser,
            f"申请整单退款，订单 {identifier}",
            stream=stream,
            shop=shop,
            plan={
                "tool": "refund_order",
                "arguments": {"purchase_id": first["purchase_id"], "refund_scope": "full"},
            },
        )
        _, content = _turn_payload(response, stream=stream)
        assert identifier in content and "确认退款" in content
    assert "之前待确认" in content
    result, _ = _turn_payload(
        await _chat(client, browser, "确认退款", stream=stream), stream=stream
    )
    assert _ui(result)["purchase_id"] == second.purchase_id and _ui(result)["stage"] == "refunded"
    assert _ui((await _status(client, browser, first["purchase_id"])).json())["stage"] == "paid"
    assert await _operations(shop, "refund") == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("target", ["mo_missing", "mo_one 和 mo_two"])
async def test_explicit_invalid_or_ambiguous_switch_never_refunds(
    shop: ShopHttp, stream: bool, target: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    first = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    first_order = next(b["order_id"] for b in first["blocks"] if b["type"] == "payment")
    _, content = _turn_payload(
        await _chat(client, browser, f"申请整单退款，订单 {first_order}", stream=stream),
        stream=stream,
    )
    assert "确认退款" in content
    _, content = _turn_payload(
        await _chat(client, browser, f"申请整单退款，订单 {target}", stream=stream), stream=stream
    )
    assert "之前待确认的退款申请已取消" in content
    _, content = _turn_payload(
        await _chat(client, browser, "确认退款", stream=stream), stream=stream
    )
    assert "没有待确认" in content
    assert await _operations(shop, "refund") == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_partial_scope_change_clears_pending_full_refund(
    shop: ShopHttp, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    first = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    url = "/api/v1/guest/chat" + ("/stream" if stream else "")
    _, content = _turn_payload(
        await client.post(
            url,
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "申请整单退款",
                "include_completion": True,
                "order_action": {
                    "action": "request_full_refund",
                    "purchase_id": first["purchase_id"],
                },
            },
        ),
        stream=stream,
    )
    assert "确认退款" in content
    _, content = _turn_payload(
        await _chat(client, browser, "改一下，只退键盘", stream=stream, shop=shop), stream=stream
    )
    assert "仅支持整单" in content and "之前的退款申请已取消" in content
    _, content = _turn_payload(
        await _chat(client, browser, "确认退款", stream=stream), stream=stream
    )
    assert "没有待确认" in content
    assert await _operations(shop, "refund") == 0
