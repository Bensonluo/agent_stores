"""Visitor HTTP contract for the bounded model overview."""

from typing import Any

import pytest
from sqlalchemy import select

from app.commerce_provider.catalog import VirtualCatalog, default_taxonomy
from app.models.database.session import ChatSession
from app.models.schemas.commerce import CatalogItem
from app.tests.evaluation.test_guest_commerce_flow import ShopHttp, _boot, _chat, _ui
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


def use_catalog_taxonomy(shop: ShopHttp, monkeypatch: pytest.MonkeyPatch) -> None:
    async def categories(_owner, *, category_ids=None):
        taxonomy = default_taxonomy()
        if category_ids is not None:
            return taxonomy.model_copy(
                update={
                    "categories": [c for c in taxonomy.categories if c.category_id in category_ids]
                }
            )
        return taxonomy

    monkeypatch.setattr(shop.port, "catalog_categories", categories)


async def test_natural_recommendation_exposes_same_distinct_models_to_planner_and_visitor(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
):
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    response = await _chat(
        shop.browsers.first,
        browser,
        "送女友一副降噪耳机，预算400元内",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "耳机"}},
    )
    assert response.status_code == 200, response.text
    ui = _ui(response.json())
    items = next(block["items"] for block in ui["blocks"] if block["type"] == "catalog")
    assert len(items) == 5
    assert len({item["product_id"] for item in items}) == 5
    tool_response = " ".join(
        str(message.content)
        for message in shop.provider.tool_messages[-1]
        if message.role == "tool"
    )
    assert all(item["sku_id"] in tool_response for item in items)


async def test_visitor_and_planner_see_evidence_backed_conflicts(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    evidence = "主动降噪耳机"
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": "主动降噪、蓝牙连接",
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
                        "attributes": {"降噪": ["主动降噪"]},
                    },
                },
            },
            None,
        ]
    )
    response = await _chat(shop.browsers.first, browser, f"我要{evidence}，并说明退货条件。")
    assert response.status_code == 200, response.text
    items = next(
        block["items"] for block in _ui(response.json())["blocks"] if block["type"] == "catalog"
    )
    conflicts = [item for item in items if item.get("requirement_conflicts")]
    assert conflicts and all(
        item["requirement_conflicts"][0]["actual"] == "无降噪" for item in conflicts
    )
    assert any(
        item["attributes"].get("降噪") == "主动降噪" and not item.get("requirement_conflicts")
        for item in items
    )
    tool_response = " ".join(
        str(message.content)
        for message in shop.provider.tool_messages[-1]
        if message.role == "tool"
    )
    assert "requirement_conflicts" in tool_response


@pytest.mark.parametrize("stream", [False, True])
async def test_selected_comparison_preserves_verified_conflicts_across_turns(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    from app.tests.evaluation.test_guest_commerce_flow import _BROWSER, _scope, _turn_payload

    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    async def product(_owner: int, sku: str) -> CatalogItem:
        index = catalog.parse_sku_id(sku)
        assert index is not None
        return catalog.materialize(index)

    monkeypatch.setattr(shop.port, "search_products", search)
    monkeypatch.setattr(shop.port, "get_product", product)
    browser = await _boot(shop.browsers.first)
    evidence = "主动降噪耳机"
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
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
                        "attributes": {"降噪": ["主动降噪"]},
                    },
                },
            },
            None,
        ]
    )
    first = await _chat(shop.browsers.first, browser, f"我要{evidence}。", stream=stream)
    payload, _ = _turn_payload(first, stream=stream)
    view = _ui(payload)
    choices = next(block["items"] for block in view["blocks"] if block["type"] == "catalog")
    bad = next(item for item in choices if item.get("requirement_conflicts"))
    good = next(item for item in choices if item["attributes"].get("降噪") == "主动降噪")
    selected = [bad["sku_id"], good["sku_id"]]
    shop.provider.plans.extend(
        [
            {
                "tool": "compare_products",
                "arguments": {"sku_ids": selected, "attribute_keys": ["降噪"]},
            },
            None,
        ]
    )
    response = await shop.browsers.first.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "比较这些商品。",
            "include_completion": True,
            "shopping_action": {
                "action": "compare_items",
                "purchase_id": view["purchase_id"],
                "version": view["version"],
                "message_id": payload["message_id"],
                "sku_ids": selected,
            },
        },
    )
    result, text = _turn_payload(response, stream=stream)
    compared = _ui(result)
    items = next(block["items"] for block in compared["blocks"] if block["type"] == "catalog")
    assert [item["sku_id"] for item in items] == selected
    assert items[0]["requirement_conflicts"][0]["actual"] == "无降噪"
    assert not items[1].get("requirement_conflicts")
    assert {item["sku_id"] for item in compared["comparison"]["items"]} == set(selected)
    assert "不符合降噪要求" in text

    # Only the two compared products are actionable, but review of a single
    # item must not strand the visitor there or reactivate the old card.
    async def click(
        receipt: dict[str, Any], action: str, **selection: Any
    ) -> tuple[dict[str, Any], str]:
        current = _ui(receipt)
        response = await shop.browsers.first.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "查看选购商品。",
                "include_completion": True,
                "shopping_action": {
                    "action": action,
                    "purchase_id": current["purchase_id"],
                    "version": current["version"],
                    "message_id": receipt["message_id"],
                    **selection,
                },
            },
        )
        return _turn_payload(response, stream=stream)

    assert len(choices) > 2
    assert compared["candidate_page_message_id"] == payload["message_id"]
    preview, _ = await click(result, "preview_single", sku_id=selected[1], quantity=1)
    assert _ui(preview)["candidate_page_message_id"] == payload["message_id"]
    other = next(item for item in choices if item["sku_id"] not in selected)

    async def changed_product(owner: int, sku: str) -> CatalogItem:
        live = await product(owner, sku)
        if sku == other["sku_id"]:
            return live.model_copy(update={"unit_price_minor": live.unit_price_minor + 50})
        return live

    monkeypatch.setattr(shop.port, "get_product", changed_product)
    returned, text = await click(preview, "restore_candidates")
    assert "已返回原候选列表" in text
    restored = _ui(returned)
    assert not restored.get("candidate_page_message_id")
    assert restored["version"] == view["version"] and not restored.get("bundles")
    catalog_block = next(b for b in restored["blocks"] if b["type"] == "catalog")
    shown = {item["sku_id"]: item for item in catalog_block["items"]}
    assert list(shown) == [item["sku_id"] for item in choices]
    original_page = next(b for b in view["blocks"] if b["type"] == "catalog")
    assert catalog_block["next_page_token"] == original_page["next_page_token"]
    assert shown[other["sku_id"]]["unit_price_minor"] == other["unit_price_minor"] + 50
    assert shown[bad["sku_id"]]["requirement_conflicts"][0]["actual"] == "无降噪"
    revised, _ = await click(returned, "preview_single", sku_id=other["sku_id"], quantity=1)
    assert _ui(revised)["bundles"][0]["lines"][0]["sku_id"] == other["sku_id"]
    stale, text = await click(preview, "restore_candidates")
    assert "已变化" in text
    assert _ui(stale)["bundles"][0]["lines"][0]["sku_id"] == other["sku_id"]

    # A change of task need not mutate the cart version. It must still
    # invalidate the page reference, including on a delayed button click.
    async with shop.browsers.case.maker() as db, db.begin():
        session = await db.scalar(
            select(ChatSession).where(ChatSession.id == _scope(browser)["session_id"])
        )
        assert session is not None
        session.session_metadata = {
            **(session.session_metadata or {}),
            "shopping_context": {"fields": {}},
        }
    changed, text = await click(stale, "restore_candidates")
    assert "请重新搜索" in text and not _ui(changed).get("candidate_page_message_id")


async def test_old_unverified_requirement_is_not_reestablished_by_later_search(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": "主动降噪",
                            "source": "explicit",
                            "evidence": "必须主动降噪",
                        },
                    ]
                },
            },
            None,
        ]
    )
    first = await _chat(shop.browsers.first, browser, "我必须主动降噪。")
    assert first.status_code == 200
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    second = await _chat(shop.browsers.first, browser, "我想选主动降噪耳机。请展示不同型号。")
    assert second.status_code == 200
    items = next(
        block["items"] for block in _ui(second.json())["blocks"] if block["type"] == "catalog"
    )
    assert all(not item.get("requirement_conflicts") for item in items)


async def test_current_explicit_requirement_applies_to_comparison_candidates(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {"key": "goal", "value": "耳机", "source": "explicit", "evidence": "耳机"},
                        {
                            "key": "must_have",
                            "value": "主动降噪",
                            "source": "explicit",
                            "evidence": "主动降噪",
                        },
                    ]
                },
            },
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            None,
        ]
    )
    response = await _chat(
        shop.browsers.first, browser, "我要主动降噪耳机。必要条件是主动降噪。请展示耳机目录。"
    )
    assert response.status_code == 200
    items = next(
        block["items"] for block in _ui(response.json())["blocks"] if block["type"] == "catalog"
    )
    assert any(
        item.get("requirement_conflicts") and item["attributes"]["降噪"] == "无降噪"
        for item in items
    )
    assert any(
        not item.get("requirement_conflicts") and item["attributes"]["降噪"] == "主动降噪"
        for item in items
    )


async def test_explicit_requirement_rechecks_restored_multiple_candidates_without_tools(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    async def product(_owner, sku):
        index = catalog.parse_sku_id(sku)
        assert index is not None
        return catalog.materialize(index)

    monkeypatch.setattr(shop.port, "search_products", search)
    monkeypatch.setattr(shop.port, "get_product", product)
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": "主动降噪",
                            "source": "explicit",
                            "evidence": "必须主动降噪",
                        },
                    ]
                },
            },
            None,
        ]
    )
    await _chat(shop.browsers.first, browser, "我必须主动降噪。")
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    await _chat(shop.browsers.first, browser, "展示耳机目录。")
    shop.provider.plans.extend([None])
    response = await _chat(
        shop.browsers.first, browser, "我要主动降噪耳机。必要条件是主动降噪。请展示不同型号。"
    )
    assert response.status_code == 200
    items = next(
        block["items"] for block in _ui(response.json())["blocks"] if block["type"] == "catalog"
    )
    assert any(
        item.get("requirement_conflicts") and item["attributes"]["降噪"] == "无降噪"
        for item in items
    )
    assert any(
        not item.get("requirement_conflicts") and item["attributes"]["降噪"] == "主动降噪"
        for item in items
    )


async def test_ambiguous_current_revision_does_not_turn_earlier_clause_into_warning(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": "主动降噪耳机",
                            "source": "explicit",
                            "evidence": "主动降噪耳机",
                        },
                    ]
                },
            },
            {"tool": "search_products", "arguments": {"query": "耳机"}},
            None,
        ]
    )
    response = await _chat(shop.browsers.first, browser, "我要主动降噪耳机。不要主动降噪。")
    items = next(
        block["items"] for block in _ui(response.json())["blocks"] if block["type"] == "catalog"
    )
    assert all(not item.get("requirement_conflicts") for item in items)


@pytest.mark.parametrize("prior", ["不需要主动降噪", "最好主动降噪耳机"])
async def test_reaffirmation_does_not_convert_previous_negation_to_a_requirement(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, prior: str
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": prior,
                            "source": "explicit",
                            "evidence": prior,
                        },
                    ]
                },
            },
            None,
        ]
    )
    await _chat(shop.browsers.first, browser, f"我{prior}。")
    shop.provider.plans.extend([{"tool": "search_products", "arguments": {"query": "耳机"}}, None])
    response = await _chat(shop.browsers.first, browser, "我想选主动降噪耳机。")
    items = next(
        block["items"] for block in _ui(response.json())["blocks"] if block["type"] == "catalog"
    )
    assert all(not item.get("requirement_conflicts") for item in items)


async def test_search_before_requirement_update_refreshes_candidates_and_comparison(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    evidence = "主动降噪耳机"
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "耳机",
                    "required_attributes": {
                        "evidence": evidence,
                        "attributes": {"降噪": ["主动降噪"]},
                    },
                },
            },
            {"tool": "search_products", "arguments": {"query": "键盘"}},
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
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
                "tool": "compare_products",
                "arguments": {
                    "sku_ids": ["SKU-00007168", "SKU-00001024"],
                    "attribute_keys": ["连接"],
                },
            },
            None,
        ]
    )
    response = await _chat(shop.browsers.first, browser, f"我要{evidence}和一把键盘，比较一下。")
    assert response.status_code == 200, response.text
    ui = _ui(response.json())
    items = [
        item for block in ui["blocks"] if block["type"] == "catalog" for item in block["items"]
    ]
    headphones = next(item for item in items if item["sku_id"] == "SKU-00007168")
    keyboard = next(item for item in items if item["sku_id"] == "SKU-00001024")
    assert headphones["requirement_conflicts"][0]["actual"] == "无降噪"
    assert not keyboard.get("requirement_conflicts")
    assert ui["comparison"] is not None
    tool_response = " ".join(
        str(message.content)
        for message in shop.provider.tool_messages[-1]
        if message.role == "tool"
    )
    assert "refreshed_candidates" in tool_response
    assert "requirement_conflicts" in tool_response


async def test_search_without_reliable_mapping_stays_unverified_after_context_update(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
):
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    evidence = "主动降噪耳机"
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "耳机",
                    "required_attributes": {
                        "evidence": "用户没说过的话",
                        "attributes": {"降噪": ["主动降噪"]},
                    },
                },
            },
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": evidence,
                            "source": "explicit",
                            "evidence": evidence,
                        },
                    ]
                },
            },
            None,
        ]
    )
    response = await _chat(shop.browsers.first, browser, f"我要{evidence}。")
    assert response.status_code == 200, response.text
    ui = _ui(response.json())
    items = next(block["items"] for block in ui["blocks"] if block["type"] == "catalog")
    assert all(
        not item.get("requirement_conflicts") and not item.get("requirement_conditions")
        for item in items
    )
    tool_response = " ".join(
        str(message.content)
        for message in shop.provider.tool_messages[-1]
        if message.role == "tool"
    )
    assert "missing checks are unverified" in tool_response


@pytest.mark.parametrize(
    "repeat_mapping", [None, {"evidence": "用户没说过", "attributes": {"降噪": ["主动降噪"]}}]
)
async def test_search_before_context_all_conflict_and_repeat_without_mapping(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, repeat_mapping
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        # Pin the all-conflict fixture to provider facts, independent of the
        # default browse order or how many brands are represented on page one.
        from app.models.schemas.commerce import CatalogFilters

        return catalog.search(
            query=query,
            filters=CatalogFilters(attributes={"降噪": ["无降噪"]}),
            sort=sort,
            page_size=page_size,
            page_token=page_token,
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    evidence = "主动降噪耳机"
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "耳机",
                    "group_by_model": False,
                    "page_size": 3,
                    "required_attributes": {
                        "evidence": evidence,
                        "attributes": {"降噪": ["主动降噪"]},
                    },
                },
            },
            {
                "tool": "search_products",
                "arguments": {
                    "query": "耳机",
                    "group_by_model": False,
                    "page_size": 3,
                    **({"required_attributes": repeat_mapping} if repeat_mapping else {}),
                },
            },
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": evidence,
                            "source": "explicit",
                            "evidence": evidence,
                        },
                    ]
                },
            },
            None,
        ]
    )
    response = await _chat(shop.browsers.first, browser, f"我要{evidence}。")
    assert response.status_code == 200, response.text
    data = response.json()
    items = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
    assert items and all(item["requirement_conflicts"][0]["actual"] == "无降噪" for item in items)
    assert "不符合降噪要求" in str(data)
    assert "以下商品不符合必要条件，仅供对比" in data["content"]
    assert "\n商品：" not in data["content"]


@pytest.mark.parametrize(
    "first_value,latest_value", [("无降噪", "主动降噪"), ("主动降噪", "无降噪")]
)
async def test_requirement_refresh_uses_latest_facts_after_repeated_search(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, first_value, latest_value
):
    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()
    calls = 0

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        nonlocal calls
        calls += 1
        page = catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )
        value = first_value if calls == 1 else latest_value
        return page.model_copy(
            update={
                "items": [
                    item.model_copy(update={"attributes": {**item.attributes, "降噪": value}})
                    for item in page.items
                ]
            }
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    browser = await _boot(shop.browsers.first)
    evidence = "主动降噪耳机"
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "耳机",
                    "group_by_model": False,
                    "page_size": 2,
                    "required_attributes": {
                        "evidence": evidence,
                        "attributes": {"降噪": ["主动降噪"]},
                    },
                },
            },
            {
                "tool": "search_products",
                "arguments": {"query": "耳机", "group_by_model": False, "page_size": 2},
            },
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": evidence,
                            "source": "explicit",
                            "evidence": evidence,
                        },
                    ]
                },
            },
            None,
        ]
    )
    response = await _chat(shop.browsers.first, browser, f"我要{evidence}。")
    assert response.status_code == 200, response.text
    items = next(
        block["items"] for block in _ui(response.json())["blocks"] if block["type"] == "catalog"
    )
    assert all(item["attributes"]["降噪"] == latest_value for item in items)
    assert all(
        bool(item.get("requirement_conflicts")) == (latest_value == "无降噪") for item in items
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_conflicting_model_prose_is_not_shown_with_known_mismatch(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, stream
):
    from app.services.llm.base import LLMResponse
    from app.tests.evaluation.test_guest_commerce_flow import _turn_payload

    use_catalog_taxonomy(shop, monkeypatch)
    catalog = VirtualCatalog()
    first_page = catalog.search(query="耳机", page_size=5).items
    selected_skus = [
        next(item.sku_id for item in first_page if item.attributes["降噪"] == value)
        for value in ("无降噪", "主动降噪")
    ]

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(shop.port, "search_products", search)
    original = shop.provider.generate_with_tools

    async def model(messages, tools):
        if not shop.provider.plans:
            return LLMResponse(content="这款无降噪耳机满足主动降噪，推荐购买。", model="test")
        return await original(messages, tools)

    monkeypatch.setattr(shop.provider, "generate_with_tools", model)
    browser = await _boot(shop.browsers.first)
    evidence = "主动降噪耳机"
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "耳机",
                    "required_attributes": {
                        "evidence": evidence,
                        "attributes": {"降噪": ["主动降噪"]},
                    },
                },
            },
            {
                "tool": "update_shopping_context",
                "arguments": {
                    "changes": [
                        {
                            "key": "must_have",
                            "value": evidence,
                            "source": "explicit",
                            "evidence": evidence,
                        }
                    ]
                },
            },
            {
                "tool": "compare_products",
                "arguments": {
                    "sku_ids": selected_skus,
                    "attribute_keys": ["降噪"],
                },
            },
        ]
    )
    response = await _chat(shop.browsers.first, browser, f"我要{evidence}，请比较。", stream=stream)
    _, content = _turn_payload(response, stream=stream)
    assert "这款无降噪耳机满足主动降噪" not in content
    assert "不符合降噪要求" in content
    assert all(sku in content for sku in selected_skus)
    assert "商品对比：" in content
    regular, conflicts = content.split("以下商品不符合必要条件，仅供对比：")
    assert selected_skus[0] not in regular.split("\n商品：")[-1]
    assert selected_skus[0] in conflicts
