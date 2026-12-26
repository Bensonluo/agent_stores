"""Policy, store capabilities and order lists compose without changing orders."""

from typing import Any

import pytest

from app.services.commerce.visitor_routing import read_only_service
from app.tests.evaluation.test_guest_commerce_flow import (
    ShopHttp,
    _boot,
    _business,
    _chat,
    _turn_payload,
    blocked_dns,  # noqa: F401
    case,  # noqa: F401
    shop,  # noqa: F401
    visitors,  # noqa: F401
)


@pytest.mark.parametrize(
    "message",
    [
        "查询订单",
        "怎么给孩子解释什么是发票？",
        "发票有哪几联？",
        "怎样设计一张优惠券？",
        "正品和假货有什么区别？",
        "这个优惠券和发票有什么区别？",
        "查看最近订单并取消最后一单",
        "帮我找个耳机，能在门店自提吗？",
        "翻译一下你们门店几点关门",
        "Show me my orders and refund the newest one.",
        "发票能开吗？帮我看看还有什么东西可以买？",
    ],
)
def test_read_only_selector_does_not_consume_other_requests(message: str) -> None:
    assert read_only_service(message) is None


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("好嘞，谢谢啦，thanks～", ("不客气",)),
        ("Thank you very much!", ("You're welcome",)),
        ("我在本店下过哪些订单？", ("当前没有订单",)),
        ("今晚可以去实体店自提吗？营业到几点？", ("未提供实际门店地址", "营业时间")),
        (
            "Can I pick up at your physical store? What are the opening hours?",
            ("No physical store address", "opening hours"),
        ),
        ("本店退款什么时候到账？另外，质量问题退货邮费谁承担？", ("没有实际到账", "平台承担")),
        (
            "How long does a refund take and who pays return postage?",
            ("no bank processing delay", "Buyers pay for a change of mind"),
        ),
        ("查最近订单，顺便问一下开不开发票？", ("当前没有订单", "不开具真实发票")),
    ],
)
async def test_complete_read_request_uses_local_data_even_when_model_is_down(
    shop: ShopHttp,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    message: str,
    expected: tuple[str, ...],
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    before = await _business(shop)

    async def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(shop.provider, "generate", unavailable)
    reply = await _chat(client, browser, message, stream=stream)
    payload, content = _turn_payload(reply, stream=stream)
    assert all(part in content for part in expected), content
    assert payload.get("ui") is None
    assert await _business(shop) == before
    assert not shop.provider.tool_messages


def test_partial_refund_question_does_not_swallow_new_shopping_request() -> None:
    from app.services.commerce.visitor_routing import partial_refund_information

    assert partial_refund_information("这笔订单我只想退一个商品，能操作吗？")
    assert not partial_refund_information("这笔订单我只想退一个商品，能操作吗？再推荐一个新品。")
    assert not partial_refund_information(
        "Can I request a partial refund? Also recommend a replacement."
    )


@pytest.mark.parametrize("stream", [True, False])
async def test_gratitude_after_unpaid_order_preserves_purchase_when_model_is_down(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    from app.tests.evaluation.test_guest_commerce_flow import _order, _quoted, _status, _ui

    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    order = await _order(shop, client, browser, quote)
    before = await _business(shop)

    async def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(shop.provider, "generate", unavailable)
    payload, answer = _turn_payload(
        await _chat(client, browser, "谢谢你", stream=stream),
        stream=stream,
    )
    assert "不客气" in answer and payload.get("ui") is None
    assert await _business(shop) == before
    status = _ui((await _status(client, browser, order["purchase_id"])).json())
    assert status["stage"] == "awaiting_payment" and status["version"] == order["version"]
