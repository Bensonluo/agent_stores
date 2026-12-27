"""Exercise the public transports, state, real tool registry and a scripted planner."""

import json
from typing import Any

import pytest

from app.services.commerce.turn_plan import split_order_read
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _chat,
    _history,
    _operations,
    _order,
    _pay,
    _quoted,
    _scope,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_conversations import visitors as visitors
from app.tests.evaluation.test_human_conversation import case as case


@pytest.mark.parametrize(
    "message",
    [
        "帮我翻译：查我的最近订单，推荐一种新品",
        "如果订单123没到，推荐其他商品",
        "帮我查最近订单，然后确认下单",
        "查订单123，查订单234，推荐旅行用品",
        "帮我查其他商家的订单123，找几款替代品",
        "查最近订单，退款多久到账？",
        "Show my recent orders and confirm the payment",
        "Don't check order 123, recommend an alternative",
        "查最近订单，推荐一款给我并申请退款",
    ],
)
def test_no_context_free_subtask(message: str) -> None:
    assert split_order_read(message) == (message, None)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("read", "answer"),
    [("查一下我的最近订单", "当前没有订单"), ("查订单 ABC-123", "没有找到可查询的该订单")],
)
async def test_order_catalog_policy_one_turn(
    shop: Any, monkeypatch: Any, stream: bool, read: str, answer: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    question = "拆封试听可以退货吗？"
    message = f"{read}，推荐一款耳机。{question}"

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps({"route": "mixed", "confidence": 0.98, "policy_question": question}),
            model="test",
        )

    async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "商品需保持完好。", []

    original = shop.provider.generate_with_tools
    offered: set[str] = set()

    async def catalog(messages: Any, tools: Any) -> LLMResponse:
        offered.update(tool["function"]["name"] for tool in tools)
        response: LLMResponse = await original(messages, tools)
        return response

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    monkeypatch.setattr(shop.provider, "generate_with_tools", catalog)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    payload, text = _turn_payload(
        await _chat(client, browser, message, stream=stream), stream=stream
    )
    assert answer in text and text.count(answer) == 1
    assert "商品需保持完好" in text
    assert "commerce_search_products" in offered
    assert not (
        offered
        & {
            "commerce_prepare_checkout",
            "commerce_update_cart_lines",
            "commerce_refund_order",
            "commerce_list_recent_orders",
        }
    )
    assert any(block["type"] == "catalog" for block in _ui(payload)["blocks"])
    assert await _operations(shop) == 0
    messages = (await _history(client, browser))["messages"]
    assert messages[-2]["content"] == message
    assert messages[-1]["content"] == text
    assert sum(m["content"] == message for m in messages) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_independent_read_failure_keeps_candidates(
    shop: Any, monkeypatch: Any, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    async def unavailable(*args: Any, **kwargs: Any) -> str:
        raise TimeoutError

    monkeypatch.setattr("app.services.commerce.timeline.recent_order_summary", unavailable)
    payload, text = _turn_payload(
        await _chat(
            client,
            browser,
            "Recommend a headset and show my orders",
            stream=stream,
            shop=shop,
            plan={"tool": "search_products", "arguments": {"query": "耳机"}},
        ),
        stream=stream,
    )
    assert "Order lookup is temporarily unavailable" in text
    assert any(block["type"] == "catalog" for block in _ui(payload)["blocks"])


@pytest.mark.parametrize("stream", [False, True])
async def test_detour_cannot_discard_or_confirm_a_pending_refund(shop: Any, stream: bool) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))
    staged = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "申请整单退款",
            "order_action": {"action": "request_full_refund", "purchase_id": paid["purchase_id"]},
        },
    )
    assert "确认退款" in staged.json()["content"]
    payload, text = _turn_payload(
        await _chat(
            client,
            browser,
            "查一下最近订单，推荐一款耳机",
            stream=stream,
            shop=shop,
            plan={"tool": "search_products", "arguments": {"query": "耳机"}},
        ),
        stream=stream,
    )
    assert "已付款" in text and "申请已取消" not in text
    assert any(block["type"] == "catalog" for block in _ui(payload)["blocks"])
    assert await _operations(shop, "refund") == 0
    # A read-only interruption is never an answer to the prior confirmation.
    await _chat(client, browser, "确认退款", stream=stream)
    assert await _operations(shop, "refund") == 1
