"""An intervening question cannot refresh a changed shopping proposal."""

import json
from typing import Any

import pytest

from app.models.database.commerce import MockCommerceObject
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _chat,
    _operations,
    _scope,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_conversations import visitors as visitors
from app.tests.evaluation.test_human_conversation import case as case


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("case_kind", ["empty", "answered", "mixed"])
async def test_unanswered_shopping_turn_does_not_reuse_previous_bundle(
    shop: Any, monkeypatch: Any, stream: bool, case_kind: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            {
                "tool": "build_bundles",
                "arguments": {
                    "options": [
                        {"label": "旧方案", "lines": [{"sku_id": "ANC-02", "quantity": 1}]},
                    ]
                },
            },
            None,
        ]
    )
    initial, _ = _turn_payload(
        await _chat(client, browser, "推荐一副耳机", stream=stream), stream=stream
    )
    assert not _ui(initial)["bundles_stale"]

    original_planner = shop.provider.generate_with_tools

    async def planner(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content="可以继续讨论方案。" if case_kind == "answered" else "", model="test"
        )

    monkeypatch.setattr(shop.provider, "generate_with_tools", planner)
    if case_kind == "mixed":

        async def router(*args: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content=json.dumps(
                    {"route": "mixed", "confidence": 0.99, "policy_question": "退货政策是什么？"},
                    ensure_ascii=False,
                ),
                model="test",
            )

        async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
            return "商品完好时可退。", []

        monkeypatch.setattr(shop.provider, "generate", router)
        monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    text = (
        "继续选耳机。退货政策是什么？"
        if case_kind == "mixed"
        else "请恢复一个显示器和键盘的方案，保留购物车里的耳机。"
    )
    latest, reply = _turn_payload(await _chat(client, browser, text, stream=stream), stream=stream)
    view = _ui(latest)
    assert view["bundles_stale"] is (case_kind == "empty")
    if case_kind == "empty":
        assert "本次选购请求未完成" in reply and "购物车未变化" in reply
        blocked = await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "加入所选方案",
                "include_completion": True,
                "shopping_action": {
                    "action": "add_bundle",
                    "purchase_id": view["purchase_id"],
                    "version": view["version"],
                    "message_id": initial["message_id"],
                    "bundle_index": 0,
                },
            },
        )
        _, blocked_text = _turn_payload(blocked, stream=stream)
        assert "变化" in blocked_text
        assert await _operations(shop, "update_cart") == 0
        monkeypatch.setattr(shop.provider, "generate_with_tools", original_planner)
        shop.provider.plans.extend(
            [
                {"tool": "search_products", "arguments": {"query": "耳机"}},
                {
                    "tool": "build_bundles",
                    "arguments": {
                        "options": [
                            {"label": "重新生成", "lines": [{"sku_id": "ANC-02", "quantity": 1}]},
                        ]
                    },
                },
                None,
            ]
        )
        refreshed, _ = _turn_payload(
            await _chat(client, browser, "重新生成耳机方案", stream=stream), stream=stream
        )
        assert _ui(refreshed)["bundles_stale"] is False
    elif case_kind == "mixed":
        assert "商品完好时可退" in reply


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("typed", [False, True])
async def test_price_change_requires_explicit_bundle_refresh_after_policy_questions(
    shop: Any, monkeypatch: Any, stream: bool, typed: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    async def add_bundle(
        payload: dict[str, Any], view: dict[str, Any], *, purchase_id: str | None = None
    ):
        if not typed:
            action = (
                f"请将方案 1 加入购物车（方案凭据 {payload['message_id']}，版本 {view['version']}）"
            )
            return await _chat(client, browser, action, stream=stream)
        return await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "加入所选方案",
                "include_completion": True,
                "shopping_action": {
                    "action": "add_bundle",
                    "purchase_id": purchase_id or view["purchase_id"],
                    "version": view["version"],
                    "message_id": payload["message_id"],
                    "bundle_index": 0,
                },
            },
        )

    search = {"tool": "search_products", "arguments": {"query": "耳机"}}
    build = {
        "tool": "build_bundles",
        "arguments": {
            "options": [
                {"label": "耳机", "lines": [{"sku_id": "ANC-02", "quantity": 1}]},
            ]
        },
    }
    shop.provider.plans.extend([search, build, None])
    initial = await _chat(client, browser, "推荐一副耳机", stream=stream)
    first, _ = _turn_payload(initial, stream=stream)
    view = _ui(first)
    assert view["bundles"][0]["total_minor"] == 30400

    async with shop.port.sessions() as db, db.begin():
        row = await db.get(MockCommerceObject, "stock:ANC-02")
        assert row is not None
        row.payload = {**row.payload, "unit_price_minor": 30500}

    original_router = shop.provider.generate

    async def mixed_router(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "mixed",
                    "confidence": 0.99,
                    "reason": "test",
                    "policy_question": "退货政策",
                    "policy_relation": "general",
                },
                ensure_ascii=False,
            ),
            model="test",
        )

    async def policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "商品完好时可退。", []

    monkeypatch.setattr(shop.provider, "generate", mixed_router)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    for _ in range(2):
        response = await _chat(client, browser, "继续选耳机，退货政策是什么", stream=stream)
        latest, _ = _turn_payload(response, stream=stream)
        view = _ui(latest)
        assert view["bundles_stale"] is True
        assert view["bundles"][0]["total_minor"] == 30500
    monkeypatch.setattr(shop.provider, "generate", original_router)
    blocked = await add_bundle(latest, view)
    _, content = _turn_payload(blocked, stream=stream)
    assert "变化" in content
    assert await _operations(shop, "update_cart") == 0

    shop.provider.plans.extend([search, build, None])
    refreshed = await _chat(client, browser, "重新核算这个方案", stream=stream)
    new, _ = _turn_payload(refreshed, stream=stream)
    fresh = _ui(new)
    assert fresh["bundles_stale"] is False
    assert fresh["bundles"][0]["total_minor"] == 30500
    if typed:
        wrong = await add_bundle(new, fresh, purchase_id="11111111-1111-4111-8111-111111111111")
        _, content = _turn_payload(wrong, stream=stream)
        assert "变化" in content
        assert await _operations(shop, "update_cart") == 0
        shop.provider.plans.extend([search, build, None])
        new, _ = _turn_payload(
            await _chat(client, browser, "重新核算这个方案", stream=stream), stream=stream
        )
        fresh = _ui(new)
    added = await add_bundle(new, fresh)
    result, _ = _turn_payload(added, stream=stream)
    cart = next(block["cart"] for block in _ui(result)["blocks"] if block["type"] == "cart")
    assert cart["subtotal_minor"] == 30500
    assert await _operations(shop, "update_cart") == 1
    await add_bundle(new, fresh)
    assert await _operations(shop, "update_cart") == 1
