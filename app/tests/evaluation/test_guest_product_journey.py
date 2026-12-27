"""A single guest journey crosses shopping, payment and post-sale services.

Model tool choices are scripted, while HTTP, persistence and business writes
run through the real local application and simulated provider.
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from app.models.database.commerce import MockCommerceObject
from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _chat,
    _counts,
    _operations,
    _scope,
    _status,
    _stream_parse,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_conversations import visitors as visitors
from app.tests.evaluation.test_human_conversation import case as case


@pytest.mark.parametrize("stream", [False, True])
async def test_existing_cart_does_not_hide_mixed_or_button_comparison(
    shop: Any, monkeypatch: Any, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
        )
    cart = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner, cart.purchase_id, [CartLineSelection(sku_id="KEY-01", quantity=1)], cart.version
    )
    # The built-in catalogue has only one headphone model with colour variants.
    # Give the test provider two distinct models so recommendation deduplication
    # still runs while the visitor can actually compare two models.
    async with shop.port.sessions() as db, db.begin():
        row = await db.get(MockCommerceObject, "stock:ANC-03")
        assert row is not None
        row.payload = {**row.payload, "product_id": "second-headphone-model"}

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {"route": "mixed", "confidence": 0.99, "policy_question": "拆封试听可以退货吗？"},
                ensure_ascii=False,
            ),
            model="test",
        )

    async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "商品需保持完好。", [
            {"source_type": "faq", "faq_id": "returns", "excerpt": "保持完好"}
        ]

    original = shop.provider.generate_with_tools

    async def empty_final(messages: Any, tools: Any) -> LLMResponse:
        result = await original(messages, tools)
        return result if result.tool_calls else LLMResponse(content="", model="test")

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.provider, "generate_with_tools", empty_final)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            {
                "tool": "compare_products",
                "arguments": {"sku_ids": ["ANC-02", "ANC-03"], "attribute_keys": ["color", "续航"]},
            },
            None,
        ]
    )
    message = "换个新需求：我想买一副400元以内的蓝牙耳机，必须是主动降噪，请推荐两款比较。拆封试听可以退货吗？"
    first = await _chat(client, browser, message, stream=stream)
    payload, text = _turn_payload(first, stream=stream)
    view = _ui(payload)
    assert "商品对比" in text and "ANC-02" in text and "ANC-03" in text
    assert "color" in text and "续航: 未提供" in text
    assert "售后政策" in text and "商品需保持完好" in text
    assert view["version"] == cart.version
    assert [
        line["sku_id"]
        for block in view["blocks"]
        if block["type"] == "cart"
        for line in block["cart"]["lines"]
    ] == ["KEY-01"]

    shop.provider.plans.extend(
        [
            {
                "tool": "compare_products",
                "arguments": {"sku_ids": ["ANC-02", "ANC-03"], "attribute_keys": ["color", "续航"]},
            },
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "比较选中的商品",
            "include_completion": True,
            "shopping_action": {
                "action": "compare_items",
                "purchase_id": view["purchase_id"],
                "version": view["version"],
                "message_id": payload["message_id"],
                "sku_ids": ["ANC-02", "ANC-03"],
            },
        },
    )
    second, text = _turn_payload(response, stream=stream)
    assert "商品对比" in text and "ANC-02" in text and "ANC-03" in text
    assert "续航: 未提供" in text and "购物车保持不变" in text
    assert "处理超时" not in text
    assert _ui(second)["version"] == cart.version


@pytest.mark.parametrize("stream", [False, True])
async def test_search_with_existing_cart_projects_candidates_when_model_gives_no_prose(
    shop: Any, monkeypatch: Any, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
        )
    cart = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner, cart.purchase_id, [CartLineSelection(sku_id="KEY-01", quantity=1)], cart.version
    )
    original = shop.provider.generate_with_tools

    async def empty_final(messages: Any, tools: Any) -> LLMResponse:
        result = await original(messages, tools)
        return result if result.tool_calls else LLMResponse(content="", model="test")

    monkeypatch.setattr(shop.provider, "generate_with_tools", empty_final)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    payload, text = _turn_payload(
        await _chat(client, browser, "推荐耳机", stream=stream), stream=stream
    )
    assert "ANC-02" in text and "购物车保持不变" in text
    assert "暂时无法生成推荐理由" in text and "继续寻找其他候选" in text
    assert "模拟购物车已保存" not in text and "处理超时" not in text
    assert _ui(payload)["version"] == cart.version


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("with_cart", [False, True])
@pytest.mark.parametrize("english", [False, True])
async def test_empty_shopping_prose_in_mixed_request_explains_candidates(
    shop: Any,
    monkeypatch: Any,
    stream: bool,
    with_cart: bool,
    english: bool,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
        )
    current = await shop.service.start(owner)
    if with_cart:
        current = await shop.service.update_cart_lines(
            owner,
            current.purchase_id,
            [CartLineSelection(sku_id="KEY-01", quantity=1)],
            current.version,
        )
    await shop.port._seed()
    async with shop.port.sessions() as db, db.begin():
        row = await db.get(MockCommerceObject, "stock:ANC-03")
        assert row is not None
        row.payload = {**row.payload, "product_id": "second-headphone-model"}
    question = "Can I return an opened item?" if english else "拆封试听可以退货吗？"
    message = (
        "Recommend headphones. Can I return an opened item?"
        if english
        else "推荐耳机。拆封试听可以退货吗？"
    )

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {"route": "mixed", "confidence": 0.99, "policy_question": question},
                ensure_ascii=False,
            ),
            model="test",
        )

    async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "Return policy text." if english else "商品需保持完好。", []

    original = shop.provider.generate_with_tools

    async def empty_final(messages: Any, tools: Any) -> LLMResponse:
        result = await original(messages, tools)
        return result if result.tool_calls else LLMResponse(content="", model="test")

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.provider, "generate_with_tools", empty_final)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    payload, text = _turn_payload(
        await _chat(client, browser, message, stream=stream), stream=stream
    )
    assert (
        "couldn't generate recommendation reasons" if english else "暂时无法生成推荐理由"
    ) in text
    assert ("select two to compare" if english else "选择两款进行比较") in text
    assert ("Return policy text." if english else "商品需保持完好") in text
    assert "ANC-02" in text and "ANC-03" in text
    assert _ui(payload)["version"] == current.version
    if with_cart:
        assert ("Your cart is unchanged" if english else "购物车保持不变") in text
        lines = [
            line
            for block in _ui(payload)["blocks"]
            if block["type"] == "cart"
            for line in block["cart"]["lines"]
        ]
        assert [line["sku_id"] for line in lines] == ["KEY-01"]


@pytest.mark.parametrize("stream", [False, True])
async def test_bundle_preview_survives_a_comparison_within_the_same_turn(
    shop: Any, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
        )
    current = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner,
        current.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=1)],
        current.version,
    )
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "显示器"}},
            {"tool": "search_products", "arguments": {"query": "键盘"}},
            {
                "tool": "build_bundles",
                "arguments": {
                    "budget_yuan": 5000,
                    "options": [
                        {
                            "label": "办公组合",
                            "lines": [
                                {"sku_id": "MON-01", "quantity": 1},
                                {"sku_id": "KEY-01", "quantity": 1},
                            ],
                        },
                    ],
                },
            },
            {
                "tool": "compare_products",
                "arguments": {"sku_ids": ["MON-01", "KEY-01"], "attribute_keys": ["color"]},
            },
            None,
        ]
    )
    reply = await _chat(
        client, browser, "显示器和键盘各一件，新增预算5000元，先试算", stream=stream
    )
    payload, text = _turn_payload(reply, stream=stream)
    view = _ui(payload)
    assert view["comparison"] and "商品对比" in text
    first = view["bundles"][0]
    assert "方案 1" in text and "加入后购物车共" in text
    assert all(line["name"] in text.split("商品对比")[0] for line in first["lines"])
    assert "购物车保持不变" in text and view["version"] == cart.version


@pytest.mark.parametrize("stream", [False, True])
async def test_guest_office_bundle_checkout_and_refund_continuity(
    shop: Any, monkeypatch: Any, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    scope = _scope(browser)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == scope["session_id"])
        )

    # Fixed test-only provider facts matching the product-review scenario.
    await shop.port._seed()
    async with shop.port.sessions() as db, db.begin():
        for sku, price in [
            ("ANC-02", 21200),
            ("MON-01", 92100),
            ("MON-02", 99400),
            ("KEY-01", 26500),
            ("KEY-02", 28300),
        ]:
            row = await db.get(MockCommerceObject, "stock:" + sku)
            assert row is not None
            row.payload = {**row.payload, "unit_price_minor": price, "available_quantity": 10}

    current = await shop.service.start(owner)
    current = await shop.service.update_cart_lines(
        owner,
        current.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=1)],
        current.version,
    )
    assert current.stage == "cart"

    # Script only semantic decisions. Run every budget, scope and replacement
    # through real provider calculations and the same guest HTTP session.
    async def propose(
        text: str,
        budget: int,
        scenario: str,
        monitor: str,
        keyboard: str,
        changes: list[dict[str, str]],
    ) -> dict[str, Any]:
        shop.provider.plans.extend(
            [
                {"tool": "update_shopping_context", "arguments": {"changes": changes}},
                {"tool": "search_products", "arguments": {"query": "显示器"}},
                {"tool": "search_products", "arguments": {"query": "键盘"}},
                {
                    "tool": "build_bundles",
                    "arguments": {
                        "budget_yuan": budget,
                        "options": [
                            {
                                "label": scenario,
                                "lines": [
                                    {"sku_id": monitor, "quantity": 1},
                                    {"sku_id": keyboard, "quantity": 1},
                                ],
                            },
                        ],
                    },
                },
                None,
            ]
        )
        reply = await _chat(client, browser, text, stream=stream)
        payload, _ = _turn_payload(reply, stream=stream)
        view = _ui(payload)
        assert view["bundles"], payload
        # All of these turns are read-only previews with only the original
        # headphones in the cart, irrespective of the budget calculation.
        cart = next(block["cart"] for block in view["blocks"] if block["type"] == "cart")
        assert [(line["sku_id"], line["quantity"]) for line in cart["lines"]] == [("ANC-02", 1)]
        assert view["version"] == current.version
        return payload

    def field(key: str, value: str, evidence: str) -> dict[str, str]:
        return {"key": key, "value": value, "source": "explicit", "evidence": evidence}

    initial = await propose(
        "新增显示器和键盘预算1200元",
        1200,
        "办公组合",
        "MON-01",
        "KEY-01",
        [field("budget", "1200", "1200"), field("budget_scope", "added", "新增")],
    )
    first = _ui(initial)["bundles"][0]
    assert first["total_minor"] == 118600
    assert first["cart_preview"]["scope"] == "added"
    assert first["cart_preview"]["before_minor"] == 21200
    assert first["cart_preview"]["after_minor"] == 139800
    assert first["cart_preview"]["remaining_minor"] == 1400
    whole = await propose(
        "预算包含整车",
        1200,
        "办公组合",
        "MON-01",
        "KEY-01",
        [field("budget_scope", "cart", "整车")],
    )
    assert _ui(whole)["bundles"][0]["cart_preview"]["remaining_minor"] == -19800
    old = f"请将方案 1 加入购物车（方案凭据 {initial['message_id']}，版本 {current.version}）"
    blocked = await _chat(client, browser, old, stream=stream)
    assert _ui(_turn_payload(blocked, stream=stream)[0])["version"] == current.version
    wireless = await propose(
        "只算新增商品，换无线键盘",
        1200,
        "无线方案",
        "MON-01",
        "KEY-02",
        [field("budget_scope", "added", "新增")],
    )
    assert _ui(wireless)["bundles"][0]["total_minor"] == 120400
    assert _ui(wireless)["bundles"][0]["cart_preview"]["remaining_minor"] == -400
    restored = await propose("换回原有线键盘", 1200, "办公组合", "MON-01", "KEY-01", [])
    assert _ui(restored)["bundles"][0]["total_minor"] == 118600
    hdmi = await propose(
        "电脑只有 HDMI，键盘别换",
        1200,
        "HDMI 组合",
        "MON-02",
        "KEY-01",
        [field("must_have", "HDMI", "HDMI")],
    )
    assert _ui(hdmi)["bundles"][0]["total_minor"] == 125900
    assert _ui(hdmi)["bundles"][0]["cart_preview"]["remaining_minor"] == -5900
    assert _ui(hdmi)["bundles"][0]["previous_total_minor"] == 118600
    assert _ui(hdmi)["bundles"][0]["replacement_delta_minor"] == 7300
    preview_payload = await propose(
        "把新增预算提高到1300元",
        1300,
        "HDMI 组合",
        "MON-02",
        "KEY-01",
        [field("budget", "1300", "1300")],
    )
    bundle = _ui(preview_payload)["bundles"][0]
    assert bundle["total_minor"] == 125900
    assert bundle["cart_preview"]["after_minor"] == 147100
    assert bundle["cart_preview"]["remaining_minor"] == 4100

    async def answer_policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "无理由退货运费由顾客承担。", []

    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", answer_policy)
    # Route a mixed inquiry through the actual guest endpoint, using a scripted
    # semantic decision. The policy callback is a bounded, read-only fixture.
    original_router = shop.provider.generate

    async def mixed_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "reason": "test",
                    "policy_question": "退货运费谁承担",
                    "policy_relation": "general",
                },
                ensure_ascii=False,
            ),
            model="test",
        )

    monkeypatch.setattr(shop.provider, "generate", mixed_router)
    policy_response = await _chat(
        client, browser, "继续考虑刚才的组合，退货运费谁承担", stream=stream
    )
    policy_payload, policy_content = _turn_payload(policy_response, stream=stream)
    assert "运费" in policy_content
    monkeypatch.setattr(shop.provider, "generate", original_router)
    resumed = _ui(policy_payload)
    assert resumed["bundles"][0]["total_minor"] == 125900
    assert not resumed["bundles_stale"]

    msg = f"请将方案 1 加入购物车（方案凭据 {policy_payload['message_id']}，版本 {resumed['version']}）"
    added = await _chat(client, browser, msg, stream=stream)
    assert added.status_code == 200, added.text
    added_payload, _ = _turn_payload(added, stream=stream)
    cart = _ui(added_payload)
    lines = next(block["cart"]["lines"] for block in cart["blocks"] if block["type"] == "cart")
    assert {line["sku_id"]: line["quantity"] for line in lines} == {
        "ANC-02": 1,
        "MON-02": 1,
        "KEY-01": 1,
    }
    old_response = await _chat(client, browser, msg, stream=stream)
    old_payload, old_content = _turn_payload(old_response, stream=stream)
    assert "变化" in old_content
    assert _ui(old_payload)["version"] == cart["version"]
    quote_response = await _chat(client, browser, "结算", stream=stream)
    quote = _ui(_turn_payload(quote_response, stream=stream)[0])
    assert quote["approval"]["total_minor"] == 147100

    fields = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )

    async def confirm(view: dict[str, Any]) -> dict[str, Any]:
        response = await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **scope,
                "message": "确认",
                "include_completion": True,
                "approval_action": {key: view["approval"][key] for key in fields},
            },
        )
        assert response.status_code == 200, response.text
        return _ui(_turn_payload(response, stream=stream)[0])

    ordered = await confirm(quote)
    assert ordered["stage"] == "awaiting_payment"
    paid = await confirm(ordered)
    assert paid["stage"] == "paid"
    assert _ui((await _status(client, browser, paid["purchase_id"])).json())["stage"] == "paid"
    assert await _counts(shop) == {"order": 1, "payment": 1}

    async def assistance(action: str) -> str:
        response = await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **scope,
                "message": "查询售后",
                "include_completion": True,
                "order_action": {"action": action, "purchase_id": paid["purchase_id"]},
            },
        )
        assert response.status_code == 200, response.text
        return _turn_payload(response, stream=stream)[1]

    async def partial_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "shopping",
                    "confidence": 0.99,
                    "reason": "test",
                    "refund_scope": "partial",
                }
            ),
            model="test",
        )

    monkeypatch.setattr(shop.provider, "generate", partial_router)
    shop.provider.plans.extend(
        [
            {
                "tool": "refund_order",
                "arguments": {"purchase_id": paid["purchase_id"], "refund_scope": "partial"},
            },
            None,
        ]
    )
    partial = await _chat(client, browser, "只退键盘", stream=stream)
    assert "仅支持整单" in _turn_payload(partial, stream=stream)[1]
    assert await shop.conversation.refund_confirmations.load(owner, scope["session_id"]) is None
    assert await _operations(shop, "refund") == 0
    monkeypatch.setattr(shop.provider, "generate", original_router)

    staged = await assistance("request_full_refund")
    assert "确认退款" in staged
    assert await _operations(shop, "refund") == 0
    assert "运费" in await assistance("view_return_policy")
    cancelled = await _chat(client, browser, "取消", stream=stream)
    assert _ui(_turn_payload(cancelled, stream=stream)[0])["stage"] == "paid"
    assert await _operations(shop, "refund") == 0
    await assistance("request_full_refund")
    refunded = await _chat(client, browser, "确认退款", stream=stream)
    assert _ui(_turn_payload(refunded, stream=stream)[0])["stage"] == "refunded"
    await _chat(client, browser, "确认退款", stream=stream)
    assert await _operations(shop, "refund") == 1


@pytest.mark.skipif(os.getenv("RUN_COMMERCE_BRIDGE") != "1", reason="opt-in React to ASGI journey")
@pytest.mark.parametrize("language", ["zh", "en"])
async def test_react_guest_product_journey(
    shop: Any, monkeypatch: Any, tmp_path: Path, language: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    scope = _scope(browser)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == scope["session_id"])
        )
    await shop.port._seed()
    async with shop.port.sessions() as db, db.begin():
        for sku, price in [
            ("ANC-02", 21200),
            ("MON-01", 92100),
            ("MON-02", 99400),
            ("KEY-01", 26500),
        ]:
            row = await db.get(MockCommerceObject, "stock:" + sku)
            assert row is not None
            row.payload = {**row.payload, "unit_price_minor": price, "available_quantity": 10}
    current = await shop.service.start(owner)
    await shop.service.update_cart_lines(
        owner,
        current.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=1)],
        current.version,
    )
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "1300",
                            "source": "explicit",
                            "evidence": "1300",
                        },
                        {
                            "key": "budget_scope",
                            "value": "added",
                            "source": "explicit",
                            "evidence": "adding" if language == "en" else "新增",
                        },
                    ]
                },
            },
            {"tool": "search_products", "arguments": {"query": "显示器"}},
            {"tool": "search_products", "arguments": {"query": "键盘"}},
            {
                "tool": "build_bundles",
                "arguments": {
                    "budget_yuan": 1300,
                    "options": [
                        {
                            "label": "办公组合",
                            "lines": [
                                {"sku_id": "MON-01", "quantity": 1},
                                {"sku_id": "KEY-01", "quantity": 1},
                            ],
                        },
                    ],
                },
            },
            None,
        ]
    )
    (tmp_path / "fixture.json").write_text(
        json.dumps({"visitor": browser, "scope": scope}, ensure_ascii=False)
    )

    async def answer_policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return (
            "The customer pays return shipping."
            if language == "en"
            else "无理由退货运费由顾客承担。"
        ), []

    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", answer_policy)
    original_router = shop.provider.generate

    async def mixed_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "reason": "test",
                    "policy_question": "退货运费谁承担",
                    "policy_relation": "general",
                },
                ensure_ascii=False,
            ),
            model="test",
        )

    async def partial_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "shopping",
                    "confidence": 0.99,
                    "reason": "test",
                    "refund_scope": "partial",
                }
            ),
            model="test",
        )

    root = Path(__file__).resolve().parents[3]
    frontend = (
        root.parent / "portfolio-fe"
        if os.getenv("COMMERCE_BRIDGE_PORTFOLIO") == "1"
        else root / "frontend"
    )
    env = {**os.environ, "COMMERCE_BRIDGE_DIR": str(tmp_path), "COMMERCE_BRIDGE_LANG": language}
    process = await asyncio.create_subprocess_exec(
        str(frontend / "node_modules/.bin/jest"),
        "--watchman=false",
        "--runInBand",
        "--runTestsByPath",
        "components/__tests__/product-journey-bridge.test.tsx",
        cwd=frontend,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    requests: list[dict[str, Any]] = []
    try:
        # The frontend now verifies the active purchase on mount. This is an
        # additional read, not one of the 18 journey interactions below.
        for index in range(19):
            request_path = tmp_path / f"journey-request-{index}.json"
            async with asyncio.timeout(20):
                while not request_path.exists():
                    if process.returncode is not None:
                        output, _ = await process.communicate()
                        pytest.fail(f"React journey stopped at {index}: {output.decode()}")
                    await asyncio.sleep(0.02)
            request = json.loads(request_path.read_text())
            if index == 0:
                assert request["body"] is None and "/commerce/purchases/active?" in request["url"]
                response = await client.get(request["url"], headers=_BROWSER)
                assert response.status_code == 200, response.text
                assert _ui(response.json())["purchase_id"] == current.purchase_id
                assert _ui(response.json())["stage"] == "cart"
                response_temp = tmp_path / f"journey-response-{index}.tmp"
                response_temp.write_text(
                    json.dumps({"stream": False, "body": response.json()}, ensure_ascii=False)
                )
                response_temp.replace(tmp_path / f"journey-response-{index}.json")
                continue
            step = index - 1
            requests.append(request)
            if step == 2:
                monkeypatch.setattr(shop.provider, "generate", mixed_router)
            elif step == 3:
                monkeypatch.setattr(shop.provider, "generate", original_router)
            elif step == 8:
                monkeypatch.setattr(shop.provider, "generate", partial_router)
                shop.provider.plans.extend(
                    [
                        {
                            "tool": "refund_order",
                            "arguments": {
                                "purchase_id": current.purchase_id,
                                "refund_scope": "partial",
                            },
                        },
                        None,
                    ]
                )
            elif step == 9:
                monkeypatch.setattr(shop.provider, "generate", original_router)
            if request["body"] is None:
                response = await client.get(request["url"], headers=_BROWSER)
                result = {"stream": False, "body": response.json()}
                assert _ui(result["body"])["purchase_id"] == current.purchase_id
                assert _ui(result["body"])["stage"] == "paid"
            else:
                response = await client.post(request["url"], headers=_BROWSER, json=request["body"])
                result = {"stream": True, "body": response.text}
            assert response.status_code == 200, response.text
            if result["stream"]:
                content, receipts, traces = _stream_parse(response.text)
                assert len(receipts) == 1
                view = _ui(receipts[0])
                if step == 0:
                    assert view["shopping_context"]["fields"]["budget_scope"]["value"] == "added"
                    assert view["bundles"][0]["total_minor"] == 118600
                    assert view["bundles"][0]["cart_preview"]["before_minor"] == 21200
                    assert view["bundles"][0]["cart_preview"]["after_minor"] == 139800
                    assert view["bundles"][0]["cart_preview"]["remaining_minor"] == 11400
                if step == 1:
                    assert view["bundles"][0]["previous_total_minor"] == 118600
                    assert view["bundles"][0]["replacement_delta_minor"] == 7300
                    assert view["bundles"][0]["cart_preview"]["after_minor"] == 147100
                    assert view["bundles"][0]["cart_preview"]["scope"] == "added"
                    assert view["bundles"][0]["cart_preview"]["remaining_minor"] == 4100
                if step == 2:
                    assert ("return shipping" if language == "en" else "运费") in content
                    assert view["bundles"][0]["total_minor"] == 125900
                if step == 3:
                    lines = next(b["cart"]["lines"] for b in view["blocks"] if b["type"] == "cart")
                    assert {line["sku_id"]: line["quantity"] for line in lines} == {
                        "ANC-02": 1,
                        "MON-02": 1,
                        "KEY-01": 1,
                    }
                if step == 4:
                    assert view["approval"]["total_minor"] == 147100
                if step in (5, 6):
                    assert view["stage"] == ("awaiting_payment" if step == 5 else "paid")
                    assert any(t["stage"] == "cs.confirm" and t["status"] == "end" for t in traces)
                if step == 6:
                    assert await _counts(shop) == {"order": 1, "payment": 1}
                    result = {"stream": True, "body": "data: processing\n\n"}
                if step in (8, 10, 12, 13, 15):
                    assert view["purchase_id"] == current.purchase_id and view["stage"] == "paid"
                    assert await _operations(shop, "refund") == 0
                if step == 8:
                    assert (
                        await shop.conversation.refund_confirmations.load(
                            owner, scope["session_id"]
                        )
                        is None
                    )
                if step == 12:
                    assert ("return shipping" if language == "en" else "运费") in content
                if step == 16:
                    assert view["stage"] == "refunded"
                if step == 17:
                    assert await _operations(shop, "refund") == 1
            response_temp = tmp_path / f"journey-response-{index}.tmp"
            response_temp.write_text(json.dumps(result, ensure_ascii=False))
            response_temp.replace(tmp_path / f"journey-response-{index}.json")
        output, _ = await asyncio.wait_for(process.communicate(), 20)
        assert process.returncode == 0, output.decode()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert requests[1]["body"]["shopping_action"]["action"] == "preview_bundle_replacement"
    assert requests[3]["body"]["shopping_action"]["action"] == "add_bundle"
    assert requests[5]["body"]["approval_action"]["action"] == "confirm_order"
    assert requests[6]["body"]["approval_action"]["action"] == "confirm_payment"
    assert requests[7]["body"] is None and current.purchase_id in requests[7]["url"]
    assert requests[10]["body"]["order_action"]["purchase_id"] == current.purchase_id
    assert requests[12]["body"]["order_action"]["action"] == "view_return_policy"
    assert await _counts(shop) == {"order": 1, "payment": 1}
    assert await _operations(shop, "refund") == 1
