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
    shop: ShopHttp,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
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


@pytest.mark.parametrize("stream", [True, False])
async def test_semantic_multiple_policy_topics_persist_all_citations(
    shop: ShopHttp,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    import json

    from app.services.llm.base import LLMResponse
    from app.tests.evaluation.test_guest_commerce_flow import _history

    async def route(*_args: Any, **_kwargs: Any) -> LLMResponse:
        return LLMResponse(
            model="test",
            content=json.dumps(
                {
                    "route": "support",
                    "confidence": 0.99,
                    "policy_topics": ["returns_policy", "modify_address"],
                }
            ),
        )

    client = shop.browsers.first
    browser = await _boot(client)
    before = await _business(shop)
    monkeypatch.setattr(shop.provider, "generate", route)
    payload, text = _turn_payload(
        await _chat(
            client,
            browser,
            "演示退款后得打包寄回吗？还会收我的真实地址吗？",
            stream=stream,
        ),
        stream=stream,
    )
    assert "无需寄回商品" in text and "不收取真实地址" in text
    assert payload.get("ui") is None and await _business(shop) == before
    saved = (await _history(client, browser))["messages"][-1]
    assert len(saved["citations"]) == 2
    assert not shop.provider.tool_messages


@pytest.mark.parametrize("stream", [True, False])
async def test_confirmation_process_question_preserves_quote_and_refund_pending(
    shop: ShopHttp,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    from app.tests.evaluation.test_guest_commerce_flow import (
        _BROWSER,
        _operations,
        _pay,
        _quoted,
        _scope,
        _status,
        _ui,
    )

    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    question = "如果点确认下单，还要再点一次付款么？我是在问流程。"
    before = await _business(shop)
    payload, answer = _turn_payload(
        await _chat(client, browser, question, stream=stream), stream=stream
    )
    assert "下单和付款需要分别确认" in answer and payload.get("ui") is None
    assert await _business(shop) == before
    assert _ui((await _status(client, browser, quote["purchase_id"])).json())["stage"] == "quoted"
    # The original structured card explicitly identifies the prior quote;
    # an intervening informational reply does not authorize a typed confirmation.
    fields = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    ordered = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认下单",
            "approval_action": {key: quote["approval"][key] for key in fields},
        },
    )
    order = _ui(ordered.json())
    assert order["stage"] == "awaiting_payment"
    paid = await _pay(shop, client, browser, order)
    assert paid["stage"] == "paid"
    staged = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "申请整单退款",
            "order_action": {"action": "request_full_refund", "purchase_id": paid["purchase_id"]},
        },
    )
    assert staged.status_code == 200 and "确认退款" in staged.json()["content"]
    before = await _business(shop)

    async def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(shop.provider, "generate", unavailable)
    payload, answer = _turn_payload(
        await _chat(client, browser, question, stream=stream), stream=stream
    )
    assert "下单和付款需要分别确认" in answer and payload.get("ui") is None
    assert await _business(shop) == before and await _operations(shop, "refund") == 0
    confirmed = await _chat(client, browser, "确认退款")
    assert _ui(confirmed.json())["stage"] == "refunded"
    assert await _operations(shop, "refund") == 1


@pytest.mark.parametrize("stream", [True, False])
async def test_status_and_general_policy_use_authoritative_sources_together(
    shop: ShopHttp,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    import json

    from app.services.llm.base import LLMResponse
    from app.tests.evaluation.test_guest_commerce_flow import (
        _BROWSER,
        _history,
        _operations,
        _order,
        _pay,
        _quoted,
        _scope,
        _ui,
    )

    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quote))
    payment = next(block for block in paid["blocks"] if block["type"] == "payment")
    staged = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "申请整单退款",
            "order_action": {"action": "request_full_refund", "purchase_id": paid["purchase_id"]},
        },
    )
    assert staged.status_code == 200
    assert _ui((await _chat(client, browser, "确认退款")).json())["stage"] == "refunded"
    before = await _business(shop)
    known_question = "退款什么时候实际到账？"
    # A valid order lookup with a second independently recognized policy needs
    # neither the planner nor a new FAQ model call.
    payload, answer = _turn_payload(
        await _chat(
            client,
            browser,
            f"查看订单 {payment['order_id']} 状态。{known_question}",
            stream=stream,
        ),
        stream=stream,
    )
    assert "已退款" in answer and "没有实际到账等待期" in answer
    assert (await _history(client, browser))["messages"][-1]["citations"]
    assert await _business(shop) == before and await _operations(shop, "refund") == 1

    # Implicit reference needs semantic routing and the actual tool. The
    # independent question also keeps its own language.
    known_question = "When will the refund appear in my bank account?"

    async def route(*_args: Any, **_kwargs: Any) -> LLMResponse:
        return LLMResponse(
            model="test",
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "policy_question": known_question,
                    "policy_relation": "general",
                    "policy_topics": ["refund_timeline"],
                }
            ),
        )

    monkeypatch.setattr(shop.provider, "generate", route)
    shop.provider.plans.append(
        {"tool": "get_order_timeline", "arguments": {"purchase_id": payment["order_id"]}}
    )
    payload, answer = _turn_payload(
        await _chat(
            client,
            browser,
            f"刚才那单退款完成了吗？{known_question}",
            stream=stream,
        ),
        stream=stream,
    )
    assert "no bank processing delay" in answer
    assert "已退款" in answer or "refunded" in answer
    assert (await _history(client, browser))["messages"][-1]["citations"]
    assert await _business(shop) == before and await _operations(shop, "refund") == 1


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("我和室友合买这单，想把订单金额退回 50%，另一半先不退。可以吗？", True),
        ("这单可以退回订单金额的一半吗？", True),
        ("可以退部分金额给我吗？", True),
        ("这单可以退款百分之三十吗？", True),
        ("Can I refund 40% of my order total?", True),
        ("Can I refund half the payment?", True),
        ("Can I get a 50% refund?", True),
        ("订单金额50%能退回吗？", True),
        ("可以退回原订单金额的30%吗？", True),
        ("订单能退款 100% 吗？", False),
        ("退款进度是50%吗？", False),
        ("Can you calculate half of the payment?", False),
        ("Can I get a 1050% refund?", False),
        ("Is the 50% refund rate accurate?", False),
        ("想退这单一半的金额，还想再买别的商品，可以吗？", False),
        ("Can I refund 50% and recommend another product?", False),
        ("确认退款百分之五十。", False),
        ("改成退回订单金额的一半，可以吗？", False),
    ],
)
def test_partial_refund_information_understands_amount_subsets(message, expected):
    from app.services.commerce.visitor_routing import partial_refund_information

    assert partial_refund_information(message) is expected
