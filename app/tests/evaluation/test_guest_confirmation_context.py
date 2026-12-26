"""Visitor HTTP confirmations must stay bound to the question that was asked."""

import pytest

from app.models.database.session import ChatSession
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    ShopHttp,
    _boot,
    _chat,
    _history,
    _operations,
    _order,
    _pay,
    _quoted,
    _scope,
    _status,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import blocked_dns as blocked_dns
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


async def _prepare(shop: ShopHttp, stage: str):
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    if stage != "quoted":
        view = await _order(shop, client, browser, view)
    if stage in {"paid", "refund"}:
        view = await _pay(shop, client, browser, view)
    if stage == "refund":
        response = await client.post(
            "/api/v1/guest/chat",
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "申请整单退款",
                "include_completion": True,
                "order_action": {
                    "action": "request_full_refund",
                    "purchase_id": view["purchase_id"],
                },
            },
        )
        assert "确认退款" in response.json()["content"]
    return client, browser, view


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stage", ["quoted", "awaiting_payment", "refund"])
async def test_thanks_after_failed_lookup_does_not_resume_any_transaction(shop, stage, stream):
    client, browser, view = await _prepare(shop, stage)
    before = await _operations(shop)
    answer = await _chat(client, browser, "查一下订单 mo_12345 的状态")
    assert "没有找到" in answer.json()["content"]
    _, reply = _turn_payload(
        await _chat(client, browser, "好的，谢谢", stream=stream), stream=stream
    )
    assert "未执行新操作" in reply
    assert (
        _ui((await _status(client, browser, view["purchase_id"])).json())["stage"] == view["stage"]
    )
    assert await _operations(shop) == before


@pytest.mark.parametrize("stage", ["awaiting_payment", "refund"])
@pytest.mark.parametrize("english", [False, True])
async def test_politeness_after_successful_lookup_is_not_payment_or_refund(shop, stage, english):
    client, browser, view = await _prepare(shop, stage)
    order = next(block["order_id"] for block in view["blocks"] if block["type"] == "payment")
    query = f"Check the status of order {order}" if english else f"查询订单 {order} 的状态"
    _, reply = _turn_payload(await _chat(client, browser, query, stream=True), stream=True)
    assert ("Order status" if english else "订单状态") in reply
    before = await _operations(shop)
    thanks = "OK, thanks" if english else "好的，谢谢"
    _turn_payload(await _chat(client, browser, thanks, stream=True), stream=True)
    assert (
        _ui((await _status(client, browser, view["purchase_id"])).json())["stage"] == view["stage"]
    )
    assert await _operations(shop) == before
    # A side question keeps business progress. A bare confirm must first
    # redisplay the request, then a named confirmation can complete it.
    _turn_payload(await _chat(client, browser, "confirm", stream=True), stream=True)
    assert await _operations(shop) == before
    action = "confirm refund" if stage == "refund" else "confirm payment"
    result = await _chat(client, browser, action)
    assert _ui(result.json())["stage"] == ("refunded" if stage == "refund" else "paid")


@pytest.mark.parametrize("text", ["确认退款", "好的，谢谢"])
async def test_cleared_history_drops_old_consent_but_preserves_the_order(shop, text):
    client, browser, paid = await _prepare(shop, "refund")
    cleared = await client.delete("/api/v1/guest/history", headers=_BROWSER, params=_scope(browser))
    assert cleared.status_code == 204
    reopened = await _boot(client)
    assert reopened["session"]["session_key"] != browser["session"]["session_key"]
    assert not (await _history(client, reopened))["messages"]
    assert (await _chat(client, reopened, text)).status_code == 200
    assert _ui((await _status(client, reopened, paid["purchase_id"])).json())["stage"] == "paid"
    assert await _operations(shop, "refund") == 0


@pytest.mark.parametrize("text", ["确认退款", "确认", "confirm refund"])
async def test_multi_item_scope_answer_only_prepares_the_final_refund_prompt(shop, text):
    client, browser, paid = await _prepare(shop, "paid")
    order = next(block["order_id"] for block in paid["blocks"] if block["type"] == "payment")
    request = "I want a refund" if text == "confirm refund" else "我要退款"
    question = (await _chat(client, browser, request)).json()["content"]
    assert order in question
    _, review = _turn_payload(await _chat(client, browser, text, stream=True), stream=True)
    assert order in review and "¥" in review
    assert ("confirm refund" if text == "confirm refund" else "确认退款") in review
    assert await _operations(shop, "refund") == 0
    result = await _chat(client, browser, "确认退款")
    assert _ui(result.json())["stage"] == "refunded"
    assert await _operations(shop, "refund") == 1


async def test_same_total_requote_is_not_the_reviewed_version(shop):
    client, browser, quote = await _prepare(shop, "quoted")
    async with shop.service.sessions() as db:
        session = await db.get(ChatSession, browser["session"]["id"])
        assert session is not None and session.user_id is not None
        owner = session.user_id
    renewed = await shop.service.prepare_checkout(owner, quote["purchase_id"], quote["version"])
    assert renewed.approval is not None
    assert renewed.approval.total_minor == quote["approval"]["total_minor"]
    assert renewed.version != quote["version"]
    rejected = await _chat(client, browser, "确认下单")
    assert "变化" in rejected.json()["content"]
    assert _ui(rejected.json())["stage"] == "quoted"
    assert await _operations(shop, "order") == 0


async def test_repeating_a_bare_confirmation_does_not_pay_a_just_created_order(shop):
    client, browser, _ = await _prepare(shop, "quoted")
    first = _ui((await _chat(client, browser, "确认")).json())
    assert first["stage"] == "awaiting_payment"
    repeated = _ui((await _chat(client, browser, "确认")).json())
    assert repeated["stage"] == "awaiting_payment"
    assert await _operations(shop, "order") == 1
    assert await _operations(shop, "mock_pay") == 0
    final = _ui((await _chat(client, browser, "确认模拟付款")).json())
    assert final["stage"] == "paid"
    assert await _operations(shop, "mock_pay") == 1


async def test_looking_up_another_order_requires_review_of_the_pending_refund(shop):
    from app.models.schemas.commerce import CartLineSelection, PaymentBlock

    client, browser, first = await _prepare(shop, "refund")
    original_order = next(b["order_id"] for b in first["blocks"] if b["type"] == "payment")
    async with shop.service.sessions() as db:
        session = await db.get(ChatSession, browser["session"]["id"])
        assert session is not None and session.user_id is not None
        owner = session.user_id
    start = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner, start.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=1)], start.version
    )
    quote = await shop.service.prepare_checkout(owner, cart.purchase_id, cart.version)
    second = await shop.service.commit_checkout(owner, quote.purchase_id, quote.version)
    other_order = next(b.order_id for b in second.blocks if isinstance(b, PaymentBlock))
    assert (
        "待付款" in (await _chat(client, browser, f"查询订单 {other_order} 状态")).json()["content"]
    )
    await _chat(client, browser, "好的，谢谢")
    review = await _chat(client, browser, "确认退款")
    assert original_order in review.json()["content"] and "尚未退款" in review.json()["content"]
    assert await _operations(shop, "refund") == 0
    confirmed = await _chat(client, browser, "确认退款")
    assert _ui(confirmed.json())["stage"] == "refunded"
    assert _ui(confirmed.json())["purchase_id"] == first["purchase_id"]
    assert (await shop.service.status(owner, second.purchase_id)).stage == "awaiting_payment"
    assert await _operations(shop, "refund") == 1
