"""Guest HTTP routing must not widen an item refund to an entire order."""

import json

import pytest

from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    ShopHttp,
    _boot,
    _chat,
    _operations,
    _order,
    _pay,
    _quoted,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import (
    case as case,
)
from app.tests.evaluation.test_guest_commerce_flow import (
    shop as shop,
)
from app.tests.evaluation.test_guest_commerce_flow import (
    visitors as visitors,
)


async def _staged_order(shop: ShopHttp, client, browser):
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))
    shop.provider.plans.clear()
    shop.provider.routes.clear()
    requested = await _chat(
        client,
        browser,
        "我要退整单",
        shop=shop,
        plan={
            "tool": "refund_order",
            "arguments": {"purchase_id": paid["purchase_id"], "refund_scope": "full"},
        },
    )
    assert "确认退款" in requested.json()["content"]
    return paid


@pytest.mark.parametrize("stream", [False, True])
async def test_partial_change_cancels_pending_confirmation_over_http(shop, stream):
    client = shop.browsers.first
    browser = await _boot(client)
    await _staged_order(shop, client, browser)

    async def router(messages, **kwargs):
        return LLMResponse(
            content=json.dumps({"route": "support", "confidence": 0.9, "refund_scope": "partial"}),
            model="test",
        )

    shop.provider.generate = router
    changed = await _chat(client, browser, "我改主意了，只退键盘", stream=stream)
    payload, content = _turn_payload(changed, stream=stream)
    assert "整单" in content
    assert _ui(payload)["stage"] == "paid"
    confirmed = await _chat(client, browser, "确认退款", stream=stream)
    assert "refunded" not in confirmed.text
    assert await _operations(shop, "refund") == 0


async def test_policy_detour_and_other_visitor_do_not_clear_pending(shop):
    first, second = shop.browsers.first, shop.browsers.second
    browser = await _boot(first)
    await _staged_order(shop, first, browser)
    other = await _boot(second)

    async def router(messages, **kwargs):
        return LLMResponse(
            content=json.dumps({"route": "support", "confidence": 0.9, "refund_scope": "other"}),
            model="test",
        )

    shop.provider.generate = router
    await _chat(first, browser, "退货运费谁承担？")
    await _chat(second, other, "确认退款")
    confirmed = await _chat(first, browser, "确认退款")
    assert _ui(confirmed.json())["stage"] == "refunded"
    assert await _operations(shop, "refund") == 1


async def test_router_failure_does_not_leave_confirmable_old_scope(shop):
    client = shop.browsers.first
    browser = await _boot(client)
    await _staged_order(shop, client, browser)

    async def unavailable(messages, **kwargs):
        raise RuntimeError("model unavailable")

    shop.provider.generate = unavailable
    changed = await _chat(client, browser, "我只想退一个")
    assert "退款" in changed.json()["content"]
    await _chat(client, browser, "确认退款")
    assert await _operations(shop, "refund") == 0
