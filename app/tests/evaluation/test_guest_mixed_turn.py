"""Mixed shopping and policy turns over the actual visitor HTTP contract.

The router and evidence source are controlled substitutes, not a model evaluation.
"""

import asyncio
import json
from typing import Any

import pytest

from app.services.commerce.conversation import shopping_only_message, without_data_channels
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    ShopHttp,
    _boot,
    _history,
    _operations,
    _scope,
    _stream_parse,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize(
    ("message", "question", "expected"),
    [
        ("推荐两款400元内的耳机，拆封后能退吗？", "拆封后能退吗？", "推荐两款400元内的耳机"),
        (
            "换个新需求：我想买一副400元以内的蓝牙耳机，必须是主动降噪，请推荐两款比较。拆封试听可以退货吗？",
            "拆封试听可以退货吗？",
            "换个新需求：我想买一副400元以内的蓝牙耳机，必须是主动降噪，请推荐两款比较",
        ),
        (
            "Can I return it? Recommend two headphones under 400.",
            "Can I return it?",
            "Recommend two headphones under 400",
        ),
        ("推荐耳机，拆封后能退吗？", "拆封后是否可退？", "推荐耳机，拆封后能退吗？"),
        ("我要能拆封退货的耳机", "拆封退货", "我要能拆封退货的耳机"),
        (
            "推荐耳机，拆封能退吗？拆封能退吗？",
            "拆封能退吗？",
            "推荐耳机，拆封能退吗？拆封能退吗？",
        ),
        ("推荐耳机，拆封能退吗？", "推荐耳机，拆封能退吗？", "推荐耳机，拆封能退吗？"),
        (
            "推荐耳机，拆封能退吗并推荐键盘？",
            "拆封能退吗并推荐键盘？",
            "推荐耳机，拆封能退吗并推荐键盘？",
        ),
        (
            "Recommend headphones. Can I return it and recommend a keyboard?",
            "Can I return it and recommend a keyboard?",
            "Recommend headphones. Can I return it and recommend a keyboard?",
        ),
    ],
)
def test_shopping_only_message_removes_only_an_exact_separate_policy_clause(
    message, question, expected
):
    assert shopping_only_message(message, question) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize(
    "router_question", ["拆封试听可以退货吗？", "Can I return them after opening and testing?"]
)
async def test_mixed_policy_clause_is_not_sent_to_shopping_planner(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    available: bool,
    router_question: str,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    message = "换个新需求：我想买一副400元以内的蓝牙耳机，必须是主动降噪，请推荐两款比较。拆封试听可以退货吗？"
    question = "拆封试听可以退货吗？"
    seen = []

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {"route": "mixed", "confidence": 0.99, "policy_question": router_question}
            ),
            model="test",
        )

    async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        assert question in (*args, *kwargs.values())
        if not available:
            raise RuntimeError("source unavailable")
        return "退货须保持商品完好。", [
            {"source_type": "faq", "faq_id": "returns", "excerpt": "保持完好"}
        ]

    async def planner(messages, tools):
        seen.extend(messages)
        latest = next(m.content for m in reversed(messages) if m.role == "user")
        # Simulate the observed model failure if policy text reaches it.
        text = "推荐两款耳机。" if question not in latest else "目录没有政策信息，我无法确认。"
        return LLMResponse(content=text, model="test")

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": message,
            "include_completion": True,
            "include_citations": True,
        },
    )
    assert response.status_code == 200
    text = _stream_parse(response.text)[0] if stream else response.json()["content"]
    assert "推荐两款耳机" in text and "目录没有政策信息" not in text
    assert ("退货须保持商品完好" if available else "政策暂时无法查询") in text
    assert (
        next(m.content for m in reversed(seen) if m.role == "user")
        == "换个新需求：我想买一副400元以内的蓝牙耳机，必须是主动降噪，请推荐两款比较"
    )
    history = await _history(client, browser)
    assert history["messages"][0]["content"] == message


async def test_general_policy_lookup_runs_during_shopping_planner(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    policy_started = asyncio.Event()
    planner_started = asyncio.Event()
    original_planner = shop.provider.generate_with_tools

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {"route": "mixed", "confidence": 0.99, "policy_question": "退货政策是什么？"}
            ),
            model="test",
        )

    async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        policy_started.set()
        await asyncio.wait_for(planner_started.wait(), timeout=2)
        return "一般退货政策。", []

    async def planner(*args: Any, **kwargs: Any):
        planner_started.set()
        await asyncio.wait_for(policy_started.wait(), timeout=2)
        return await original_planner(*args, **kwargs)

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(browser), "message": "推荐耳机，退货政策是什么？"},
    )
    assert response.status_code == 200
    assert "一般退货政策" in response.json()["content"]
    assert policy_started.is_set() and planner_started.is_set()


@pytest.mark.parametrize("stream", [False, True])
async def test_policy_requirement_clear_invalidates_bundle_without_cart_write(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    question = "拆封试听能退吗？"
    calls = []

    async def route(messages, **kwargs):
        text = json.loads(messages[-1].content)["message"]
        payload = {"route": "shopping", "confidence": 0.99}
        if text == "配耳机和键盘，要求拆封能退":
            payload.update(route="mixed", policy_relation="required", policy_question=question)
        return LLMResponse(content=json.dumps(payload, ensure_ascii=False), model="test")

    async def policy(q, session_id, user_id):
        calls.append(q)
        return "商品需要完好。", [
            {"source_type": "faq", "faq_id": "returns", "excerpt": "商品需要完好。"}
        ]

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            {"tool": "search_products", "arguments": {"query": "键盘"}},
            {
                "tool": "build_bundles",
                "arguments": {
                    "options": [
                        {
                            "label": "组合",
                            "lines": [
                                {"sku_id": "ANC-02", "quantity": 1},
                                {"sku_id": "KEY-01", "quantity": 1},
                            ],
                        }
                    ]
                },
            },
            None,
        ]
    )

    async def turn(message: str):
        response = await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": message,
                "include_completion": True,
                "include_citations": True,
            },
        )
        assert response.status_code == 200, response.text
        if stream:
            _, completions, _ = _stream_parse(response.text)
            assert len(completions) == 1
            return completions[0]["ui"]
        return response.json()["ui"]

    first = await turn("配耳机和键盘，要求拆封能退")
    assert first["bundles"] and not first["bundles_stale"]
    assert first["shopping_context"]["policy_requirement"] == "要求拆封能退"
    assert await _operations(shop, "update_cart") == 0
    shop.provider.plans.extend(
        [
            {"tool": "update_shopping_context", "arguments": {"clear_policy_requirement": True}},
            None,
        ]
    )
    cleared = await turn("拆封退货条件不要求了")
    assert "policy_requirement" not in cleared["shopping_context"]
    assert cleared["bundles_stale"]
    assert await _operations(shop, "update_cart") == 0
    assert calls == [question]


@pytest.mark.parametrize("stream", [False, True])
async def test_required_policy_is_fetched_before_recommendation_and_remains_unknown(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    question = "拆封试听能退吗？"
    order: list[str] = []

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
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

    async def policy(q: str, session_id: int, user_id: int):
        order.append("policy")
        return "商品保持完好。", [
            {"source_type": "faq", "faq_id": "returns", "excerpt": "商品保持完好。"}
        ]

    original = shop.provider.generate_with_tools

    async def planner(*args: Any, **kwargs: Any):
        order.append("planner")
        return await original(*args, **kwargs)

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "推荐耳机，必须能拆封试听后退货",
            "include_completion": True,
            "include_citations": True,
        },
    )
    if stream:
        text, completions, _ = _stream_parse(response.text)
        view = completions[0]["ui"]
    else:
        result = response.json()
        text, view = result["content"], result["ui"]
    assert order[0] == "policy"
    assert order.count("policy") == 1
    assert "不能确认满足要求" in text
    assert view["shopping_context"]["policy_requirement"] == "必须能拆封试听后退货"
    assert view["policy_checks"]
    assert all(check["status"] == "unknown" for check in view["policy_checks"])
    history = await _history(client, browser)
    assert history["messages"][-1]["ui"]["policy_checks"] == view["policy_checks"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
async def test_required_policy_unavailable_does_not_claim_eligibility(
    shop: ShopHttp, monkeypatch, stream, failure
):
    client = shop.browsers.first
    browser = await _boot(client)

    async def route(*args, **kwargs):
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "policy_question": "拆封能退吗？",
                    "policy_relation": "required",
                },
                ensure_ascii=False,
            ),
            model="test",
        )

    async def unavailable(*args, **kwargs):
        raise failure("unavailable")

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", unavailable)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "必须可以拆封退的耳机",
            "include_completion": True,
        },
    )
    assert response.status_code == 200
    if stream:
        content, completions, _ = _stream_parse(response.text)
        assert len(completions) == 1
        result = completions[0]
    else:
        result = response.json()
        content = result["content"]
    assert "暂时无法查询" in content
    assert all(item["status"] == "unknown" for item in result["ui"]["policy_checks"])
    assert not result.get("citations")
    assert await _operations(shop, "update_cart") == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_mixed_turn_has_one_receipt_and_persists_policy_evidence(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,  # noqa: F811
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    question = "退货政策是什么？"
    citation: dict[str, Any] = {
        "source_type": "faq",
        "faq_id": "return-policy",
        "title": "退货政策",
        "excerpt": "请查看退货条件。",
    }

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "reason": "script",
                    "policy_question": question,
                },
                ensure_ascii=False,
            ),
            model="test",
        )

    calls: list[str] = []

    async def policy(q: str, session_id: int, user_id: int) -> tuple[str, list[dict[str, Any]]]:
        calls.append(q)
        assert session_id == browser["session"]["id"]
        assert user_id > 0
        return "政策说明：请查看退货条件。", [citation]

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "推荐耳机，顺便问退货政策是什么？",
            "include_completion": True,
            "include_citations": True,
        },
    )
    assert response.status_code == 200
    if stream:
        text, completions, _ = _stream_parse(response.text)
        assert len(completions) == 1
        assert completions[0]["ui"]["stage"] == "shopping"
        ui = completions[0]["ui"]
        assert response.text.count("event: citations") == 1
        assert "return-policy" in response.text
        assert response.text.count("data: [DONE]") == 1
    else:
        result = response.json()
        text = result["content"]
        assert result["ui"]["stage"] == "shopping"
        ui = result["ui"]
        assert result["citations"][0]["faq_id"] == "return-policy"
    assert "耳机" in text
    assert "退货条件" in text
    assert calls == [question]
    assert any(
        "Policy information or an availability notice is added to the same reply" in message.content
        and "Do not describe this internal handoff, promise a later reply" in message.content
        and "do not answer the policy question or treat it as a shopping requirement"
        in message.content
        for turn in shop.provider.tool_messages
        for message in turn
        if message.role == "system"
    )
    history = await _history(client, browser)
    rows = history["messages"]
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert rows[0]["content"] == "推荐耳机，顺便问退货政策是什么？"
    assert rows[-1]["citations"][0]["faq_id"] == "return-policy"
    assert rows[-1]["ui"]["stage"] == "shopping"
    product = next(block for block in ui["blocks"] if block["type"] == "catalog")["items"][0]
    # The backend helper mirrors the frontend's paired + unclosed block
    # filtering. Both the live reply and restored history must retain the
    # actual provider name, price and policy after that filter runs.
    product_price = f"¥{product['unit_price_minor'] // 100}.{product['unit_price_minor'] % 100:02d}"
    for displayed in (without_data_channels(text), without_data_channels(rows[-1]["content"])):
        assert product["name"] in displayed
        assert product_price in displayed
        assert "退货条件" in displayed
    # Model-origin machine channels remain hidden rather than being allowed
    # through just to make the server's readable facts visible.
    assert (
        without_data_channels("before <catalog_data>hidden</catalog_data> after") == "beforeafter"
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_policy_unavailable_does_not_hide_the_shopping_result_or_invent_evidence(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,  # noqa: F811
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "reason": "script",
                    "policy_question": "退货政策是什么？",
                },
                ensure_ascii=False,
            ),
            model="test",
        )

    async def unavailable(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        raise RuntimeError("source unavailable")

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", unavailable)
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "推荐耳机，也想了解退货政策",
            "include_completion": True,
            "include_citations": True,
        },
    )
    assert response.status_code == 200
    if stream:
        text, completions, _ = _stream_parse(response.text)
        assert len(completions) == 1
        assert completions[0]["ui"]["stage"] == "shopping"
        assert "event: citations" not in response.text
    else:
        result = response.json()
        text = result["content"]
        assert result["ui"]["stage"] == "shopping"
        assert result["citations"] == []
    assert "耳机" in text
    assert "政策暂时无法查询" in text
    history = await _history(client, browser)
    assert [row["role"] for row in history["messages"]] == ["user", "assistant"]
    assert history["messages"][-1]["citations"] == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("available", [False, True])
async def test_english_mixed_turn_policy_is_in_same_reply_or_reports_unavailable(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    available: bool,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "policy_question": "What is the return policy?",
                }
            ),
            model="test",
        )

    async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        if not available:
            raise RuntimeError("source unavailable")
        return "Returns require the item to remain in good condition.", [
            {"source_type": "faq", "faq_id": "returns", "excerpt": "Good condition required."},
        ]

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [{"tool": "search_products", "arguments": {"query": "headphones"}}, None]
    )
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "Recommend headphones and explain the return policy.",
            "include_completion": True,
            "include_citations": True,
        },
    )
    assert response.status_code == 200
    if stream:
        text, completions, _ = _stream_parse(response.text)
        assert len(completions) == 1
    else:
        text = response.json()["content"]
    if available:
        assert "Policy: Returns require the item to remain in good condition." in text
    else:
        assert "The policy answer is temporarily unavailable; please ask again." in text
    assert any(
        "Do not describe this internal handoff, promise a later reply" in message.content
        for turn in shop.provider.tool_messages
        for message in turn
        if message.role == "system"
    )
