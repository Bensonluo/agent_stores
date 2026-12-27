"""A prompt to confirm must have an authoritative, usable refund behind it."""

from typing import Any

import pytest

from app.services.commerce.conversation import refund_requires_clarification
from app.services.commerce.refund_intent import claims_refund_confirmation, requests_whole_order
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
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "message", ["申请刚才这笔组合订单的整单退款", "Please request a full refund for this order."]
)
async def test_explicit_scope_requires_staged_receipt(
    shop: ShopHttp, stream: bool, message: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))
    shop.provider.plans.clear()
    before = len(shop.provider.tool_messages)
    staged, text = _turn_payload(
        await _chat(client, browser, message, stream=stream), stream=stream
    )
    assert len(shop.provider.tool_messages) == before
    assert _ui(staged)["purchase_id"] == paid["purchase_id"]
    assert "确认退款" in text or "confirm refund" in text.lower()
    assert await _operations(shop, "refund") == 0
    confirmation = "确认退款" if "申请" in message else "confirm refund"
    confirmed, _ = _turn_payload(
        await _chat(client, browser, confirmation, stream=stream), stream=stream
    )
    assert _ui(confirmed)["stage"] == "refunded"
    _, repeated = _turn_payload(
        await _chat(client, browser, confirmation, stream=stream), stream=stream
    )
    assert "没有重复退款" in repeated or "already refunded" in repeated
    assert await _operations(shop, "refund") == 1


@pytest.mark.parametrize(
    "message",
    [
        "如果要申请整单退款，请问怎么办？",
        "我想申请的不是整单退款",
        "确认退款",
        "帮我申请订单1234的整单退款",
        "帮我申请另一笔订单的整单退款",
        "How do I request a full refund?",
        "Please do not request a full refund.",
        "Please request a full refund for my order at another store.",
        "翻译：我要退整单",
        "我之前申请整单退款，想看看进度",
        "我想申请整单退款但只退一个",
    ],
)
def test_unresolved_target_or_question_is_not_sole_order_consent(message: str) -> None:
    assert refund_requires_clarification(message) or not requests_whole_order(message)


@pytest.mark.parametrize("stream", [False, True])
async def test_unverified_confirmation_claim_is_not_published(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    async def fabricated(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content="已暂存 300 元退款申请，请回复确认退款。", model="test")

    monkeypatch.setattr(shop.provider, "generate_with_tools", fabricated)
    _, text = _turn_payload(
        await _chat(client, browser, "查一下交易信息", stream=stream), stream=stream
    )
    assert "已暂存" not in text and "300" not in text and "未核实到" in text
    assert await _operations(shop, "refund") == 0
    assert claims_refund_confirmation("I have staged the refund. Please confirm.")
