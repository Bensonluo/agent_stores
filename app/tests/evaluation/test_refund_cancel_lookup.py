"""A cancellation combined with an order lookup must not leave a refund pending."""

import pytest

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
    _turn_payload,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("other_order", [False, True])
@pytest.mark.parametrize("lookup_first", [False, True])
@pytest.mark.parametrize("question", [False, True])
async def test_cancel_and_lookup_does_not_leave_refund_pending(
    shop: ShopHttp, stream: bool, other_order: bool, lookup_first: bool, question: bool
):
    client = shop.browsers.first
    browser = await _boot(client)
    paid = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    order = next(block["order_id"] for block in paid["blocks"] if block["type"] == "payment")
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
                    "purchase_id": paid["purchase_id"],
                },
            },
        ),
        stream=stream,
    )
    assert "确认退款" in content
    lookup = "mo_missing123" if other_order else order
    lookup_question = f"查询订单 {lookup} 状态" + ("？" if question else "")
    message = f"{lookup_question}，不退了" if lookup_first else f"不退了，{lookup_question}"
    _, content = _turn_payload(await _chat(client, browser, message, stream=stream), stream=stream)
    assert "已取消" in content
    assert ("未找到该订单" if other_order else "订单状态：已付款") in content
    _, content = _turn_payload(
        await _chat(client, browser, "确认退款", stream=stream), stream=stream
    )
    assert "没有待确认" in content
    assert await _operations(shop, "refund") == 0


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cancel", ["我不退了", "那我不退了", "算了，不退了"])
async def test_question_sentence_then_cancel(shop: ShopHttp, stream: bool, cancel: str):
    client = shop.browsers.first
    browser = await _boot(client)
    paid = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    order = next(block["order_id"] for block in paid["blocks"] if block["type"] == "payment")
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
                    "purchase_id": paid["purchase_id"],
                },
            },
        ),
        stream=stream,
    )
    assert "确认退款" in content
    _, content = _turn_payload(
        await _chat(client, browser, f"订单 {order} 现在是什么状态？{cancel}。", stream=stream),
        stream=stream,
    )
    assert "订单状态：已付款" in content and "已取消" in content
    _, content = _turn_payload(
        await _chat(client, browser, "确认退款", stream=stream), stream=stream
    )
    assert "没有待确认" in content and await _operations(shop, "refund") == 0


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "订单 {order} 状态？如果没发货，我不退了。",
        "不退了？订单 {order} 现在是什么状态？",
        "订单 {order} 状态？我是否应该取消退款？",
    ],
)
async def test_question_or_hypothetical_keeps_pending(shop: ShopHttp, stream: bool, text: str):
    from sqlalchemy import select

    from app.models.database.session import ChatSession

    client = shop.browsers.first
    browser = await _boot(client)
    paid = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    order = next(block["order_id"] for block in paid["blocks"] if block["type"] == "payment")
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
                    "purchase_id": paid["purchase_id"],
                },
            },
        ),
        stream=stream,
    )
    assert "确认退款" in content
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        assert owner is not None
    before = await shop.conversation.refund_confirmations.load(owner, browser["session"]["id"])
    assert before is not None
    await _chat(client, browser, text.format(order=order), stream=stream)
    after = await shop.conversation.refund_confirmations.load(owner, browser["session"]["id"])
    assert after is not None and after.action_id == before.action_id
    assert await _operations(shop, "refund") == 0


def test_independent_cancel_and_conditional_clause_are_distinct():
    from app.services.commerce.conversation import explicitly_declines_refund

    assert explicitly_declines_refund("取消退款，如果之后需要我会再申请。")
    assert explicitly_declines_refund("订单状态是什么？那我不退了。")
    assert not explicitly_declines_refund("如果订单已发货，我不退了。")
    assert not explicitly_declines_refund("不退了？订单状态是什么？")
