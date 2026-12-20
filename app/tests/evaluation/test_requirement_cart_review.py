"""Guest replies explicitly explain known conflicts on conversational additions."""

from copy import deepcopy

import pytest
from sqlalchemy import select

from app.models.database.commerce import MockCommerceObject
from app.models.database.message import Message
from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import _boot, _chat, _scope, _turn_payload, _ui
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("english", [False, True])
@pytest.mark.parametrize("existing_quantity", [0, 1])
@pytest.mark.parametrize("tool_attempt", [False, True])
async def test_conflicting_conversational_addition_explains_how_to_continue(
    shop, monkeypatch, stream, english, existing_quantity, tool_attempt
):
    client = shop.browsers.first
    browser = await _boot(client)
    await shop.port._seed()
    expected = "black" if english else "黑色"
    actual = "white" if english else "白色"
    evidence = "must be black" if english else "必须黑色"
    goal = "Headphones" if english else "耳机"
    async with shop.port.sessions() as db, db.begin():
        row = await db.get(MockCommerceObject, "stock:ANC-02")
        assert row is not None
        row.payload = {**row.payload, "attributes": {"color": actual}}
    if existing_quantity:
        async with shop.browsers.case.maker() as db:
            owner = await db.scalar(
                select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
            )
        purchase = await shop.service.start(owner)
        await shop.service.update_cart_lines(
            owner,
            purchase.purchase_id,
            [CartLineSelection(sku_id="ANC-02", quantity=existing_quantity)],
            purchase.version,
        )
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {"key": "goal", "value": goal, "source": "explicit", "evidence": goal},
                        {
                            "key": "must_have",
                            "value": evidence,
                            "source": "explicit",
                            "evidence": evidence,
                        },
                    ]
                },
            },
            {
                "tool": "search_products",
                "arguments": {
                    "query": "耳机",
                    "required_attributes": {
                        "evidence": evidence,
                        "attributes": {"color": [expected]},
                    },
                },
            },
            None,
        ]
    )
    first = await _chat(client, browser, f"{goal}，{evidence}", stream=stream)
    first_payload, _ = _turn_payload(first, stream=stream)
    view = _ui(first_payload)
    # Simulate a previously validated snapshot, independently of how the
    # model produced its category mapping in the earlier turn.
    async with shop.browsers.case.maker() as db, db.begin():
        row = await db.get(Message, first_payload["message_id"])
        assert row and row.message_metadata
        metadata = deepcopy(row.message_metadata)
        item = next(
            item
            for block in metadata["commerce_ui"]["blocks"]
            if block["type"] == "catalog"
            for item in block["items"]
            if item["sku_id"] == "ANC-02"
        )
        condition = {
            "attribute": "color",
            "expected": expected,
            "evidence": evidence,
            "allowed_values": [expected],
            "scope_goal_evidence": goal,
            "scope_category_name": goal,
            "scope_sku_id": "ANC-02",
        }
        item["requirement_conditions"] = [condition]
        item["requirement_conflicts"] = [{**condition, "actual": actual}]
        row.message_metadata = metadata
    original_generate = shop.provider.generate_with_tools
    if tool_attempt:
        shop.provider.plans.extend(
            [
                {"tool": "update_shopping_context", "arguments": {"changes": []}},
                {
                    "tool": "edit_cart",
                    "arguments": {
                        "purchase_id": view["purchase_id"],
                        "expected_version": view["version"],
                        "edits": [{"operation": "add", "sku_id": "ANC-02", "quantity": 1}],
                    },
                },
                {"tool": "purchase_status", "arguments": {"purchase_id": view["purchase_id"]}},
                {
                    "tool": "edit_cart",
                    "arguments": {
                        "purchase_id": view["purchase_id"],
                        "expected_version": view["version"],
                        "edits": [{"operation": "add", "sku_id": "ANC-02", "quantity": 1}],
                    },
                },
                None,
            ]
        )
    else:

        async def contradictory_advice(*args, **kwargs):
            return LLMResponse(
                content="I cannot add this item and will lift the restriction if you confirm."
                if english
                else "系统不会推进这件商品的加入，确认仍要我就解除限制。",
                model="test",
            )

        monkeypatch.setattr(shop.provider, "generate_with_tools", contradictory_advice)
    message = (
        ("Add another ANC-02 to my cart" if english else "把 ANC-02 再加一件进购物车")
        if existing_quantity
        else ("Add this one to my cart" if english else "把这款加进购物车")
    )
    reply = await _chat(client, browser, message, stream=stream)
    payload, text = _turn_payload(reply, stream=stream)
    assert ("product or combination card" if english else "商品或方案卡") in text
    assert "解除限制" not in text and "lift the restriction" not in text
    assert expected in text and actual in text
    assert _ui(payload)["version"] == view["version"]
    if tool_attempt:
        catalog = [
            item
            for block in _ui(payload)["blocks"]
            if block["type"] == "catalog"
            for item in block["items"]
        ]
        assert any(
            item["sku_id"] == "ANC-02" and item.get("requirement_conflicts") for item in catalog
        )
    if existing_quantity:
        lines = [
            line
            for block in _ui(payload)["blocks"]
            if block["type"] == "cart"
            for line in block["cart"]["lines"]
        ]
        assert [(line["sku_id"], line["quantity"]) for line in lines] == [("ANC-02", 1)]

    if not tool_attempt and not english and not existing_quantity:

        async def other_sku(*args, **kwargs):
            return LLMResponse(content="请先查找这个商品。", model="test")

        monkeypatch.setattr(shop.provider, "generate_with_tools", other_sku)
        other = await _chat(client, browser, "把 SKU-999999 加入购物车", stream=stream)
        _, other_text = _turn_payload(other, stream=stream)
        assert "请先查找这个商品" in other_text
        assert "商品或方案卡" not in other_text

    # Once the visitor explicitly removes that requirement, the historical
    # snapshot must not permanently prevent selecting this product.
    monkeypatch.setattr(shop.provider, "generate_with_tools", original_generate)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {"changes": [{"key": "must_have", "value": None}]},
            },
            {
                "tool": "edit_cart",
                "arguments": {
                    "purchase_id": view["purchase_id"],
                    "expected_version": view["version"],
                    "edits": [{"operation": "add", "sku_id": "ANC-02", "quantity": 1}],
                },
            },
            None,
        ]
    )
    message = (
        "Black is no longer required; add this one"
        if english
        else "不再要求黑色，仍把这款加入购物车"
    )
    reply = await _chat(client, browser, message, stream=stream)
    payload, _ = _turn_payload(reply, stream=stream)
    lines = [
        line
        for block in _ui(payload)["blocks"]
        if block["type"] == "cart"
        for line in block["cart"]["lines"]
    ]
    assert [(line["sku_id"], line["quantity"]) for line in lines] == [
        ("ANC-02", existing_quantity + 1)
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("same_category", [False, True])
@pytest.mark.parametrize("invalid_quantity", [False, True])
async def test_goal_change_does_not_misapply_old_item_requirement(
    shop, stream, same_category, invalid_quantity
):
    client = shop.browsers.first
    browser = await _boot(client)
    await shop.port._seed()
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {"key": "goal", "value": "耳机", "source": "explicit", "evidence": "耳机"},
                        {
                            "key": "must_have",
                            "value": "必须黑色",
                            "source": "explicit",
                            "evidence": "必须黑色",
                        },
                    ]
                },
            },
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            None,
        ]
    )
    response = await _chat(client, browser, "耳机，必须黑色", stream=stream)
    first, _ = _turn_payload(response, stream=stream)
    view = _ui(first)
    async with shop.browsers.case.maker() as db, db.begin():
        row = await db.get(Message, first["message_id"])
        assert row and row.message_metadata
        metadata = deepcopy(row.message_metadata)
        item = next(
            item
            for block in metadata["commerce_ui"]["blocks"]
            if block["type"] == "catalog"
            for item in block["items"]
            if item["sku_id"] == "ANC-02"
        )
        condition = {
            "attribute": "color",
            "expected": "黑色",
            "evidence": "必须黑色",
            "allowed_values": ["黑色"],
            "scope_goal_evidence": "耳机",
            "scope_category_name": "耳机",
            "scope_sku_id": "ANC-02",
        }
        item["requirement_conditions"] = [condition]
        item["requirement_conflicts"] = [{**condition, "actual": item["attributes"]["color"]}]
        row.message_metadata = metadata
    goal = "推荐耳机" if same_category else "键盘"
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {"key": "goal", "value": goal, "source": "explicit", "evidence": goal}
                    ]
                },
            },
            {
                "tool": "edit_cart",
                "arguments": {
                    "purchase_id": view["purchase_id"],
                    "expected_version": view["version"],
                    "edits": [
                        {
                            "operation": "add",
                            "sku_id": "ANC-02",
                            "quantity": 99 if invalid_quantity else 1,
                        }
                    ],
                },
            },
            None,
        ]
    )
    text = f"{goal}是新的选购目标，先把这件耳机加入购物车"
    response = await _chat(client, browser, text, stream=stream)
    payload, text = _turn_payload(response, stream=stream)
    if same_category:
        assert "商品或方案卡" in text
        assert _ui(payload)["version"] == view["version"]
    else:
        assert "商品或方案卡" not in text
        candidates = [
            item
            for block in _ui(payload)["blocks"]
            if block["type"] == "catalog"
            for item in block["items"]
        ]
        assert all(not item.get("requirement_conflicts") for item in candidates)
        if invalid_quantity:
            assert _ui(payload)["version"] == view["version"]
        else:
            lines = [
                line
                for block in _ui(payload)["blocks"]
                if block["type"] == "cart"
                for line in block["cart"]["lines"]
            ]
            assert [(line["sku_id"], line["quantity"]) for line in lines] == [("ANC-02", 1)]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("change_kind", ["cart_version", "product_specification"])
async def test_status_read_after_rejection_does_not_revive_outdated_candidates(
    shop, monkeypatch, stream, change_kind
):
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {"key": "goal", "value": "耳机", "source": "explicit", "evidence": "耳机"},
                        {
                            "key": "must_have",
                            "value": "必须黑色",
                            "source": "explicit",
                            "evidence": "必须黑色",
                        },
                    ]
                },
            },
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            None,
        ]
    )
    response = await _chat(client, browser, "耳机，必须黑色", stream=stream)
    first, _ = _turn_payload(response, stream=stream)
    view = _ui(first)
    async with shop.browsers.case.maker() as db, db.begin():
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
        )
        row = await db.get(Message, first["message_id"])
        assert row and row.message_metadata
        metadata = deepcopy(row.message_metadata)
        item = next(
            item
            for block in metadata["commerce_ui"]["blocks"]
            if block["type"] == "catalog"
            for item in block["items"]
            if item["sku_id"] == "ANC-02"
        )
        condition = {
            "attribute": "color",
            "expected": "黑色",
            "evidence": "必须黑色",
            "allowed_values": ["黑色"],
            "scope_goal_evidence": "耳机",
            "scope_category_name": "耳机",
            "scope_sku_id": "ANC-02",
        }
        item["requirement_conditions"] = [condition]
        item["requirement_conflicts"] = [{**condition, "actual": item["attributes"]["color"]}]
        row.message_metadata = metadata
    shop.provider.plans.extend(
        [
            {
                "tool": "edit_cart",
                "arguments": {
                    "purchase_id": view["purchase_id"],
                    "expected_version": view["version"],
                    "edits": [{"operation": "add", "sku_id": "ANC-02", "quantity": 1}],
                },
            },
            {"tool": "purchase_status", "arguments": {"purchase_id": view["purchase_id"]}},
            None,
        ]
    )
    original = shop.provider.generate_with_tools

    async def concurrent_cart_change(messages, tools):
        result = await original(messages, tools)
        if any(
            call.get("name", "").endswith("purchase_status") for call in result.tool_calls or []
        ):
            if change_kind == "cart_version":
                await shop.service.update_cart_lines(
                    owner,
                    view["purchase_id"],
                    [CartLineSelection(sku_id="KEY-01", quantity=1)],
                    view["version"],
                )
            else:
                async with shop.port.sessions() as db, db.begin():
                    row = await db.get(MockCommerceObject, "stock:ANC-02")
                    assert row is not None
                    row.payload = {**row.payload, "attributes": {"color": "灰色"}}
        return result

    monkeypatch.setattr(shop.provider, "generate_with_tools", concurrent_cart_change)
    response = await _chat(client, browser, "把 ANC-02 再加一件进购物车", stream=stream)
    payload, text = _turn_payload(response, stream=stream)
    if change_kind == "cart_version":
        assert _ui(payload)["version"] > view["version"]
        assert not any(block["type"] == "catalog" for block in _ui(payload)["blocks"])
        assert "商品或方案卡" not in text
    else:
        items = [
            item
            for block in _ui(payload)["blocks"]
            if block["type"] == "catalog"
            for item in block["items"]
        ]
        item = next(item for item in items if item["sku_id"] == "ANC-02")
        assert (
            item["attributes"]["color"] == "灰色"
            and item["requirement_conflicts"][0]["actual"] == "灰色"
        )
        assert "商品标注 灰色" in text and "商品标注 白色" not in text


@pytest.mark.parametrize("stream", [False, True])
async def test_successful_cart_write_after_refusal_takes_precedence(shop, stream):
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {"key": "goal", "value": "耳机", "source": "explicit", "evidence": "耳机"},
                        {
                            "key": "must_have",
                            "value": "必须黑色",
                            "source": "explicit",
                            "evidence": "必须黑色",
                        },
                    ]
                },
            },
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            None,
        ]
    )
    first, _ = _turn_payload(
        await _chat(client, browser, "耳机，必须黑色", stream=stream), stream=stream
    )
    view = _ui(first)
    async with shop.browsers.case.maker() as db, db.begin():
        row = await db.get(Message, first["message_id"])
        assert row and row.message_metadata
        metadata = deepcopy(row.message_metadata)
        item = next(
            item
            for block in metadata["commerce_ui"]["blocks"]
            if block["type"] == "catalog"
            for item in block["items"]
            if item["sku_id"] == "ANC-02"
        )
        condition = {
            "attribute": "color",
            "expected": "黑色",
            "evidence": "必须黑色",
            "allowed_values": ["黑色"],
            "scope_goal_evidence": "耳机",
            "scope_category_name": "耳机",
            "scope_sku_id": "ANC-02",
        }
        item["requirement_conditions"] = [condition]
        item["requirement_conflicts"] = [{**condition, "actual": item["attributes"]["color"]}]
        row.message_metadata = metadata
    shop.provider.plans.extend(
        [
            {
                "tool": "edit_cart",
                "arguments": {
                    "purchase_id": view["purchase_id"],
                    "expected_version": view["version"],
                    "edits": [{"operation": "add", "sku_id": "ANC-02", "quantity": 1}],
                },
            },
            {
                "tool": "update_cart_lines",
                "arguments": {
                    "purchase_id": view["purchase_id"],
                    "expected_version": view["version"],
                    "lines": [{"sku_id": "KEY-01", "quantity": 1}],
                },
            },
            {"tool": "purchase_status", "arguments": {"purchase_id": view["purchase_id"]}},
            None,
        ]
    )
    response = await _chat(client, browser, "把商品加入购物车", stream=stream)
    payload, text = _turn_payload(response, stream=stream)
    assert _ui(payload)["version"] > view["version"]
    lines = [
        line
        for block in _ui(payload)["blocks"]
        if block["type"] == "cart"
        for line in block["cart"]["lines"]
    ]
    assert [(line["sku_id"], line["quantity"]) for line in lines] == [("KEY-01", 1)]
    assert "商品或方案卡" not in text
