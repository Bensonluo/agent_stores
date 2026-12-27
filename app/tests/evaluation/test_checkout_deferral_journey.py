"""Visitor defers a quote, asks a question, then resumes checkout."""

from typing import Any

import pytest
from sqlalchemy import select

from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection
from app.services.commerce.conversation import (
    defers_checkout,
    explicit_order_lookup,
    quote_refresh_request,
    staged_transaction_step,
)
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    ShopHttp,
    _boot,
    _chat,
    _counts,
    _operations,
    _order,
    _pay,
    _quoted,
    _scope,
    _search,
    _status,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize(
    "message",
    [
        "暂不支付",
        "不取消下单",
        "可以取消下单吗？",
        "退货运费怎么算？",
        "取消退款",
        "do not cancel the order",
    ],
)
def test_unrelated_or_ambiguous_turn_does_not_defer_checkout(message: str) -> None:
    assert not defers_checkout(message)


def test_other_store_order_is_not_intercepted_as_this_store_lookup() -> None:
    assert explicit_order_lookup("查一下其他商家的订单 ORD1001") is None
    assert explicit_order_lookup("Look up order ORD1001 from another store") is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("pay_later", [False, True])
async def test_deferral_card_stays_bound_after_another_tab_requotes(
    shop: ShopHttp, stream: bool, pay_later: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    old = await _quoted(shop, client, browser)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        assert owner is not None
    if pay_later:
        old = await _order(shop, client, browser, old)
        target = await shop.service.start_after_unpaid(owner, old["purchase_id"], old["version"])
    else:
        target = await shop.service.status(owner, old["purchase_id"])
    cart = await shop.service.update_cart_lines(
        owner, target.purchase_id, [CartLineSelection(sku_id="MAT-03", quantity=1)], target.version
    )
    fresh = await shop.service.prepare_checkout(owner, cart.purchase_id, cart.version)
    assert fresh.approval is not None
    action = "defer_payment" if pay_later else "defer_checkout"

    before = await _counts(shop)

    async def click(purchase_id: str, version: int) -> tuple[dict[str, Any], str]:
        response = await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "暂不支付，请查看这笔未付款订单的当前状态。"
                if pay_later
                else "暂不下单。",
                "include_completion": True,
                "order_action": {
                    "action": action,
                    "purchase_id": purchase_id,
                    "purchase_version": version,
                },
            },
        )
        payload, text = _turn_payload(response, stream=stream)
        return _ui(payload), text

    view, text = await click(old["purchase_id"], old["version"])
    assert view["purchase_id"] == old["purchase_id"]
    if pay_later:
        assert view["stage"] == "awaiting_payment" and "尚未付款" in text
        assert view["approval"] is None
    else:
        assert view["stage"] == "quoted" and view["version"] == fresh.version
        assert "变化" in text
    saved = await shop.service.status(owner, fresh.purchase_id)
    assert saved.version == fresh.version and saved.approval == fresh.approval
    if not pay_later:
        deferred, text = await click(fresh.purchase_id, fresh.version)
        assert "保留" in text and deferred["stage"] == "cart" and deferred["approval"] is None
        replay, text = await click(fresh.purchase_id, fresh.version)
        assert "变化" in text and replay["version"] == deferred["version"]
    assert await _operations(shop, "mock_pay") == 0
    assert await _counts(shop) == before


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "message", ["暂不下单。", "先不结算了", "cancel the checkout", "Not placing this order now."]
)
async def test_deferred_checkout_is_not_confirmed_by_later_acknowledgement(
    shop: ShopHttp,
    stream: bool,
    message: str,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    before = next(block["cart"]["lines"] for block in quoted["blocks"] if block["type"] == "cart")
    deferred, content = _turn_payload(
        await _chat(client, browser, message, stream=stream), stream=stream
    )
    view = _ui(deferred)
    assert view["stage"] == "cart" and view["approval"] is None
    assert (
        next(block["cart"]["lines"] for block in view["blocks"] if block["type"] == "cart")
        == before
    )
    assert "cart" in content.lower() if message.isascii() else "购物车" in content

    _turn_payload(await _chat(client, browser, "确认", stream=stream), stream=stream)
    assert await _counts(shop) == {"order": 0, "payment": 0}
    assert _ui((await _status(client, browser, view["purchase_id"])).json())["stage"] == "cart"
    keys = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    old_approval = {key: quoted["approval"][key] for key in keys}
    stale = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认下单",
            "include_completion": True,
            "approval_action": old_approval,
        },
    )
    _, stale_content = _turn_payload(stale, stream=stream)
    assert "变化" in stale_content
    assert await _counts(shop) == {"order": 0, "payment": 0}

    # Policy questions after deferral should not resurrect the old quote.
    policy = await _chat(
        client, browser, "退货政策是什么？", stream=stream, shop=shop, route="support"
    )
    policy_payload, policy_content = _turn_payload(policy, stream=stream)
    assert policy_payload.get("ui") is None
    assert "确认下单" not in policy_content
    assert _ui((await _status(client, browser, view["purchase_id"])).json())["stage"] == "cart"

    fresh, _ = _turn_payload(await _chat(client, browser, "重新结算", stream=stream), stream=stream)
    assert _ui(fresh)["stage"] == "quoted"
    ordered, _ = _turn_payload(
        await _chat(client, browser, "确认下单", stream=stream), stream=stream
    )
    assert _ui(ordered)["stage"] == "awaiting_payment"
    assert (await _counts(shop))["order"] == 1
    payment = next(block for block in _ui(ordered)["blocks"] if block["type"] == "payment")
    assert payment["status"] != "paid"


@pytest.mark.parametrize(
    ("message", "answer"),
    [
        ("先不结算。请问退货运费谁承担？", "退货运费由责任方承担。"),
        ("先不下单，退货运费谁承担？", "退货运费由责任方承担。"),
        (
            "Not placing this order now. Who pays return shipping?",
            "The responsible party pays return shipping.",
        ),
    ],
)
async def test_deferral_and_policy_question_are_both_handled(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, message: str, answer: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)

    async def policy(*args, **kwargs):
        return answer, []

    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    response = await _chat(client, browser, message)
    assert response.status_code == 200
    assert answer in response.json()["content"]
    assert _ui(response.json())["stage"] == "cart"
    assert _ui((await _status(client, browser, quoted["purchase_id"])).json())["stage"] == "cart"
    await _chat(client, browser, "确认")
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize("identifier", ["NO-SUCH-ORDER-2026", "o_1234567890abcdef"])
@pytest.mark.parametrize("stream", [False, True])
async def test_order_lookup_does_not_repeat_current_quote(
    shop: ShopHttp, identifier: str, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    payload, content = _turn_payload(
        await _chat(
            client,
            browser,
            f"我要查询订单 {identifier}，如果不存在请直接告诉我。",
            stream=stream,
            shop=shop,
            plan={"tool": "purchase_status", "arguments": {}},
        ),
        stream=stream,
    )
    assert "没有找到" in content
    assert payload.get("ui") is None
    assert _ui((await _status(client, browser, quoted["purchase_id"])).json())["stage"] == "quoted"
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize("stage", ["none", "shopping", "cart"])
@pytest.mark.parametrize("stream", [False, True])
async def test_missing_order_lookup_at_other_purchase_stages(
    shop: ShopHttp, stage: str, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    current = None
    if stage == "shopping":
        current = await _search(shop, client, browser)
    elif stage == "cart":
        quoted = await _quoted(shop, client, browser)
        async with shop.browsers.case.maker() as db:
            owner = await db.scalar(
                select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
            )
            assert owner is not None
        current = (
            await shop.service.defer_checkout(owner, quoted["purchase_id"], quoted["version"])
        ).model_dump(mode="json")
    payload, content = _turn_payload(
        await _chat(
            client,
            browser,
            "我要查询订单 NO-SUCH-ORDER-2026，如果不存在请直接告诉我。",
            stream=stream,
        ),
        stream=stream,
    )
    assert "没有找到" in content and "其他商家" in content
    assert payload.get("ui") is None
    if current is not None:
        assert (
            _ui((await _status(client, browser, current["purchase_id"])).json())["stage"] == stage
        )
    assert await _counts(shop) == {"order": 0, "payment": 0}


async def test_lookup_paid_order_while_another_purchase_is_quoted(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    paid = await _pay(
        shop,
        client,
        browser,
        await _order(shop, client, browser, await _quoted(shop, client, browser)),
    )
    order_id = next(block["order_id"] for block in paid["blocks"] if block["type"] == "payment")
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        assert owner is not None
    started = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner,
        started.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=1)],
        started.version,
    )
    quoted = await shop.service.prepare_checkout(owner, cart.purchase_id, cart.version)
    response = await _chat(client, browser, f"查询订单 {order_id} 的状态")
    assert response.status_code == 200
    assert "已付款" in response.json()["content"]
    assert response.json().get("ui") is None
    assert _ui((await _status(client, browser, quoted.purchase_id)).json())["stage"] == "quoted"


@pytest.mark.parametrize("stream", [False, True])
async def test_expired_quote_can_be_refreshed_by_referring_to_current_cart(
    shop: ShopHttp, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    old = await _quoted(shop, client, browser)
    shop.clock.advance(301)
    payload, _ = _turn_payload(
        await _chat(client, browser, "请重新结算当前购物车", stream=stream), stream=stream
    )
    fresh = _ui(payload)
    assert fresh["stage"] == "quoted" and fresh["version"] > old["version"]
    assert fresh["approval"]["quote_hash"] != old["approval"]["quote_hash"]
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize(
    "message",
    [
        "我还没决定下单，请重新核对一次价格，别下单。",
        "请重新核算一次购物车总价，暂不下单。",
        "刷新报价。不要下单",
        "Please recheck the total, don't place the order yet.",
        "I haven't decided to order. Refresh the quote.",
        "重新结算当前购物车，先不要确认下单。",
    ],
)
def test_affirmative_quote_refresh_does_not_withdraw_or_confirm(message: str) -> None:
    assert quote_refresh_request(message)
    assert not defers_checkout(message)
    for stage in ("cart", "quoted"):
        assert staged_transaction_step(message, stage) == "checkout"
    for stage in ("shopping", "awaiting_payment", "paid", "refunded", "unknown"):
        assert staged_transaction_step(message, stage) is None


@pytest.mark.parametrize(
    ("message", "deferred"),
    [
        ("先不结算，重新核对价格", True),
        ("取消报价。重新核算总价", True),
        ("重新核对价格，确认下单", False),
        ("重新核对价格，确认", False),
        ("重新核对价格，别下单。退货政策呢？", True),
        ("请问重新核对价格吗？", False),
        ("Please refresh the quote and then pay now.", False),
        ("Refresh the quote. Cancel checkout.", True),
    ],
)
def test_ambiguous_or_actual_defer_keeps_existing_handling(message: str, deferred: bool) -> None:
    assert not quote_refresh_request(message)
    assert defers_checkout(message) == deferred
    assert staged_transaction_step(message, "quoted") is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize(
    "message",
    [
        "我还没决定下单，请重新核对一次价格，别下单。",
        "Please recheck the total, don't place the order yet.",
    ],
)
async def test_reprice_and_withhold_order_keeps_a_new_confirmable_quote(
    shop: ShopHttp, stream: bool, expired: bool, message: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    old = await _quoted(shop, client, browser)
    if expired:
        shop.clock.advance(301)
    before = await _operations(shop, "quote")
    payload, content = _turn_payload(
        await _chat(client, browser, message, stream=stream), stream=stream
    )
    fresh = _ui(payload)
    assert fresh["purchase_id"] == old["purchase_id"]
    assert fresh["stage"] == "quoted" and fresh["approval"] is not None
    assert fresh["version"] > old["version"]
    assert fresh["approval"]["quote_hash"] != old["approval"]["quote_hash"]
    # Generation identifies cart edits. A reprice changes the quote/hash
    # and purchase version while keeping that cart generation stable.
    assert fresh["approval"]["generation"] == old["approval"]["generation"]
    assert fresh["approval"]["purchase_version"] == fresh["version"]
    assert await _operations(shop, "quote") == before + 1
    assert await _counts(shop) == {"order": 0, "payment": 0}
    assert ("No order has been placed." if message.isascii() else "尚未下单") in content
    # A genuine new quote retains the same cart and replaces old approval.
    assert next(b["cart"]["lines"] for b in fresh["blocks"] if b["type"] == "cart") == next(
        b["cart"]["lines"] for b in old["blocks"] if b["type"] == "cart"
    )
    old_action = {
        key: old["approval"][key]
        for key in (
            "action",
            "purchase_id",
            "purchase_version",
            "generation",
            "quote_hash",
            "total_minor",
            "currency",
        )
    }
    rejected = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认下单",
            "include_completion": True,
            "approval_action": old_action,
        },
    )
    _turn_payload(rejected, stream=stream)
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize("stream", [False, True])
async def test_reprice_text_keeps_policy_gate_and_no_order(shop: ShopHttp, stream: bool) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    old = await _quoted(shop, client, browser)
    shop.clock.advance(301)
    async with shop.browsers.case.maker() as db, db.begin():
        row = await db.get(ChatSession, browser["session"]["id"])
        assert row is not None
        row.session_metadata = {
            **(row.session_metadata or {}),
            "shopping_context": {"fields": {}, "policy_requirement": "必须支持拆封试听后退货"},
        }
    before = await _operations(shop, "quote")
    response = await _chat(client, browser, "重新核对一次价格，别下单。", stream=stream)
    payload, content = _turn_payload(response, stream=stream)
    view = _ui(payload)
    assert view["purchase_id"] == old["purchase_id"] and view["approval"] is None
    assert "尚未确认" in content
    assert await _operations(shop, "quote") == before
    assert await _counts(shop) == {"order": 0, "payment": 0}
