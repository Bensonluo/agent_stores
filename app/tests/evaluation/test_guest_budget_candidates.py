"""HTTP regression: a late budget update must reach the visible projection."""

import json

import pytest

from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import _BROWSER, _boot, _counts, _quoted, _scope
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


async def test_mixed_policy_and_late_budget_do_not_show_expensive_recommendations(
    shop, monkeypatch
):
    client = shop.browsers.first
    browser = await _boot(client)

    async def route(*args, **kwargs):
        return LLMResponse(
            content=json.dumps(
                {"route": "mixed", "confidence": 0.99, "policy_question": "退货政策是什么？"},
                ensure_ascii=False,
            ),
            model="test",
        )

    async def policy(*args, **kwargs):
        return "模拟政策内容。", []

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "budget_yuan": 1,
                    "changes": [
                        {
                            "key": "budget",
                            "value": "1元以内",
                            "source": "explicit",
                            "evidence": "1元以内",
                        },
                    ],
                },
            },
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "推荐1元以内的耳机，不要超预算。退货政策是什么？",
            "include_citations": True,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "模拟政策内容" in payload["content"]
    assert "当前已查候选没有符合预算" in payload["content"]
    assert not [
        item
        for block in payload["ui"]["blocks"]
        if block["type"] == "catalog"
        for item in block["items"]
    ]


async def test_explicit_named_product_remains_visible_but_is_not_described_as_in_budget(shop):
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "budget_yuan": 1,
                    "changes": [
                        {
                            "key": "budget",
                            "value": "1元以内",
                            "source": "explicit",
                            "evidence": "1元以内",
                        },
                    ],
                },
            },
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "预算1元以内，请查看 ANC-02。",
            "include_citations": True,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    items = [
        item
        for block in payload["ui"]["blocks"]
        if block["type"] == "catalog"
        for item in block["items"]
    ]
    assert [item["sku_id"] for item in items] == ["ANC-02"]
    assert "超出当前预算" in payload["content"]


async def test_required_policy_with_partial_budget_filter_uses_only_visible_facts(
    shop, monkeypatch
):
    client = shop.browsers.first
    browser = await _boot(client)
    question = "拆封试听能退吗？"

    async def route(*args, **kwargs):
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "policy_question": question,
                    "policy_relation": "required",
                },
                ensure_ascii=False,
            ),
            model="test",
        )

    async def policy(*args, **kwargs):
        return "商品需要保持完好。", [
            {"source_type": "faq", "faq_id": "returns", "excerpt": "商品需要保持完好。"}
        ]

    original = shop.provider.generate_with_tools

    async def planner(*args, **kwargs):
        result = await original(*args, **kwargs)
        if not result.tool_calls:
            return LLMResponse(content="推荐 ANC-04，符合预算和退货条件。", model="test")
        return result

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "耳机", "group_by_model": False}},
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "budget_yuan": 310,
                    "changes": [
                        {
                            "key": "budget",
                            "value": "310元以内",
                            "source": "explicit",
                            "evidence": "310元以内",
                        },
                    ],
                },
            },
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "推荐310元以内的耳机，必须能拆封试听后退货。",
            "include_citations": True,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    items = [
        item
        for block in payload["ui"]["blocks"]
        if block["type"] == "catalog"
        for item in block["items"]
    ]
    assert items and all(item["unit_price_minor"] <= 31000 for item in items)
    assert payload["ui"]["policy_checks"]
    assert all(
        check["status"] == "unknown" and check["sku_id"] in {item["sku_id"] for item in items}
        for check in payload["ui"]["policy_checks"]
    )
    assert "ANC-04" not in payload["content"]
    assert "未核实" in payload["content"] and "超出预算" in payload["content"]
    assert "商品需要保持完好" in payload["content"]
    assert payload["citations"]


@pytest.mark.parametrize("expired", [False, True])
async def test_new_budget_search_does_not_restate_old_quote(shop, monkeypatch, expired):
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    shop.provider.plans.clear()
    cart = next(block["cart"]["lines"] for block in quoted["blocks"] if block["type"] == "cart")
    if expired:
        shop.clock.advance(3600)

    async def route(*args, **kwargs):
        return LLMResponse(
            content=json.dumps(
                {"route": "mixed", "confidence": 0.99, "policy_question": "退货政策是什么？"},
                ensure_ascii=False,
            ),
            model="test",
        )

    async def policy(*args, **kwargs):
        return "模拟政策内容。", []

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "显示器"}},
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "budget_yuan": 1,
                    "changes": [
                        {
                            "key": "budget",
                            "value": "1元以内",
                            "source": "explicit",
                            "evidence": "1元以内",
                        },
                    ],
                },
            },
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "推荐1元以内的显示器，不要超预算。退货政策是什么？",
            "include_citations": True,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "当前已查候选没有符合预算" in payload["content"]
    assert "报价" not in payload["content"] and "确认下单" not in payload["content"]
    assert "模拟政策内容" in payload["content"]
    assert (
        next(block["cart"]["lines"] for block in payload["ui"]["blocks"] if block["type"] == "cart")
        == cart
    )
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize("quoted", [False, True])
async def test_empty_provider_result_does_not_repeat_unproven_catalog_claim(
    shop, monkeypatch, quoted
):
    client = shop.browsers.first
    browser = await _boot(client)
    cart = None
    if quoted:
        previous = await _quoted(shop, client, browser)
        cart = next(
            block["cart"]["lines"] for block in previous["blocks"] if block["type"] == "cart"
        )
        shop.provider.plans.clear()
        shop.clock.advance(3600)

    async def route(*args, **kwargs):
        return LLMResponse(
            content=json.dumps(
                {"route": "mixed", "confidence": 0.99, "policy_question": "退货政策是什么？"},
                ensure_ascii=False,
            ),
            model="test",
        )

    async def policy(*args, **kwargs):
        return "退货需保持完好。", [
            {"source_type": "faq", "faq_id": "returns", "excerpt": "保持完好"}
        ]

    original = shop.provider.generate_with_tools

    async def planner(*args, **kwargs):
        result = await original(*args, **kwargs)
        if not result.tool_calls:
            return LLMResponse(content="整个目录都没有符合的商品，其他商品也超预算。", model="test")
        return result

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "budget_yuan": 1,
                    "changes": [
                        {
                            "key": "budget",
                            "value": "1元以内",
                            "source": "explicit",
                            "evidence": "1元以内",
                        },
                    ],
                },
            },
            {"tool": "search_products", "arguments": {"query": "耳机", "max_price": 1}},
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "推荐1元以内的耳机。退货政策是什么？",
            "include_citations": True,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "当前查询未返回符合预算及其他搜索条件的候选" in payload["content"]
    assert "整个目录" not in payload["content"] and "其他商品也超预算" not in payload["content"]
    assert "退货需保持完好" in payload["content"] and payload["citations"]
    if cart is not None:
        assert (
            next(
                block["cart"]["lines"]
                for block in payload["ui"]["blocks"]
                if block["type"] == "cart"
            )
            == cart
        )
        assert "报价" not in payload["content"]


async def test_nonempty_budget_search_preserves_comparison_advice(shop, monkeypatch):
    client = shop.browsers.first
    browser = await _boot(client)
    original = shop.provider.generate_with_tools

    async def planner(*args, **kwargs):
        result = await original(*args, **kwargs)
        if not result.tool_calls:
            return LLMResponse(content="这两款可以根据颜色选择。", model="test")
        return result

    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "budget_yuan": 1000,
                    "changes": [
                        {
                            "key": "budget",
                            "value": "1000元以内",
                            "source": "explicit",
                            "evidence": "1000元以内",
                        },
                    ],
                },
            },
            {"tool": "search_products", "arguments": {"query": "耳机", "group_by_model": False}},
            {
                "tool": "compare_products",
                "arguments": {"sku_ids": ["ANC-02", "ANC-03"], "attribute_keys": ["color"]},
            },
            None,
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(browser), "message": "比较1000元以内的两款耳机。"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "这两款可以根据颜色选择" in payload["content"]
    assert payload["ui"]["comparison"]
