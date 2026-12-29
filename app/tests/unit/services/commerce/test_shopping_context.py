"""Shopping task continuity across turns without conflating durable preferences."""

import pytest

from app.models.database.message import Message
from app.models.database.session import ChatSession
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import (
    CatalogBlock,
    ProductComparison,
    RequirementCondition,
    RequirementConflict,
)
from app.services.chat.persistence import ChatMessagePersister
from app.services.commerce.bundles import build_bundle_options
from app.services.commerce.conversation import _same_shopping_needs
from app.tests.unit.services.commerce.test_watch_preference_wiring import (
    OWNER,
    SESSION_ID,
    SESSION_KEY,
    RecordingPlanner,
    make_conversation,
)


def test_bundle_context_comparison_tracks_values_not_provenance():
    one = {"fields": {"budget": {"value": "500", "source": "explicit", "evidence": "500"}}}
    same = {"fields": {"budget": {"value": "500", "source": "inferred", "evidence": "五百"}}}
    more = {"fields": {**one["fields"], "goal": {"value": "gift"}}}
    assert _same_shopping_needs(one, same)
    assert not _same_shopping_needs(one, more)
    assert not _same_shopping_needs(one, {"fields": {}})
    assert not _same_shopping_needs(None, None)


async def test_required_policy_survives_changes_and_is_explicitly_cleared():
    planner = RecordingPlanner(
        script=[
            ("update_shopping_context", {"clear": True}),
            ("search_products", {"query": "耳机"}),
            None,
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "500",
                            "source": "explicit",
                            "evidence": "500",
                        }
                    ]
                },
            ),
            None,
            ("update_shopping_context", {"policy_requirement": "必须保修一年"}),
            None,
            ("search_products", {"query": "耳机"}),
            None,
            ("update_shopping_context", {"clear_policy_requirement": True}),
            None,
        ]
    )
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    calls = []

    async def policy(question):
        calls.append(question)
        return "需要保持完好。", []

    try:
        first = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "耳机必须可以拆封退",
            policy_question="拆封能退吗？",
            policy_relation="required",
            policy_answer=policy,
        )
        assert first.ui is not None and first.ui.shopping_context is not None
        assert first.ui.shopping_context["policy_requirement"] == "拆封能退吗？"
        assert first.ui.policy_checks and all(c.status == "unknown" for c in first.ui.policy_checks)
        assert calls == ["拆封能退吗？"]
        second = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "预算改成500")
        assert second.ui is not None and second.ui.shopping_context is not None
        assert second.ui.shopping_context["policy_requirement"] == "拆封能退吗？"
        assert second.ui.shopping_context["fields"]["budget"]["value"] == "500"
        assert second.ui.policy_checks and all(
            c.status == "unknown" for c in second.ui.policy_checks
        )
        replacement = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "改成必须保修一年")
        assert replacement.ui is not None and replacement.ui.shopping_context is not None
        assert replacement.ui.shopping_context["policy_requirement"] == "必须保修一年"
        assert not _same_shopping_needs(second.ui.shopping_context, replacement.ui.shopping_context)
        changed = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "改成必须保修两年",
            policy_question="保修两年吗？",
            policy_relation="required",
            policy_answer=policy,
        )
        assert changed.ui is not None and changed.ui.shopping_context is not None
        assert changed.ui.shopping_context["policy_requirement"] == "保修两年吗？"
        assert changed.ui.shopping_context["fields"]["budget"]["value"] == "500"
        assert not _same_shopping_needs(second.ui.shopping_context, changed.ui.shopping_context)
        assert all(c.requirement == "保修两年吗？" for c in changed.ui.policy_checks)
        before = changed.ui.shopping_context
        cleared = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "保修条件不要求了")
        assert cleared.ui is not None and cleared.ui.shopping_context is not None
        assert "policy_requirement" not in cleared.ui.shopping_context
        assert not cleared.ui.policy_checks
        assert not _same_shopping_needs(before, cleared.ui.shopping_context)
        assert calls == ["拆封能退吗？", "保修两年吗？"]
    finally:
        await engine.dispose()


async def test_comparison_keeps_product_facts_when_policy_is_unverified():
    planner = RecordingPlanner(script=[("search_products", {"query": "耳机"}), None])
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)

    async def policy(question):
        return "需要保持完好。", []

    try:
        first = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "耳机必须可以拆封退",
            policy_question="拆封能退吗？",
            policy_relation="required",
            policy_answer=policy,
        )
        assert first.ui is not None
        skus = [
            item.sku_id
            for block in first.ui.blocks
            if isinstance(block, CatalogBlock)
            for item in block.items
        ][:2]
        planner.script = [
            ("compare_products", {"sku_ids": skus, "attribute_keys": ["连接", "价格"]}),
            None,
        ]
        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "比较这两款")
        assert reply.ui is not None
        assert reply.ui.comparison
        assert "商品对比：" in reply.content
        assert all(sku in reply.content for sku in skus)
        assert "未核实" in reply.content
        assert all("价格" not in item.unknown for item in reply.ui.comparison.items)
    finally:
        await engine.dispose()


async def test_policy_condition_update_must_be_grounded_in_current_message():
    from app.core.exceptions import ValidationError
    from app.services.dialogue.tools import ToolRegistry

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        registry = ToolRegistry()
        talk._register_shopping_context_tools(registry, OWNER, SESSION_ID, "预算改成500")
        tool = registry.get_tool_by_name("commerce_update_shopping_context")
        assert tool is not None
        with pytest.raises(ValidationError):
            await tool.handler({"policy_requirement": "必须保修两年"})
        assert (await talk._shopping_context(OWNER, SESSION_ID)) == {"fields": {}}
    finally:
        await engine.dispose()


async def test_context_updates_and_clears_through_agent_tool():
    planner = RecordingPlanner(
        script=[
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "400元以内",
                            "source": "explicit",
                            "evidence": "400元以内",
                        },
                        {
                            "key": "preferences",
                            "value": "浅色",
                            "source": "inferred",
                            "evidence": "送礼",
                        },
                    ]
                },
            ),
            None,
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "500元以内",
                            "source": "explicit",
                            "evidence": "500元以内",
                        }
                    ]
                },
            ),
            None,
            ("update_shopping_context", {"clear": True}),
            None,
        ]
    )
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    first = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "送礼，400元以内")
    assert first.ui is not None
    assert first.ui.shopping_context is not None
    assert first.ui.shopping_context["fields"]["budget"]["source"] == "explicit"
    assert first.ui.shopping_context["fields"]["preferences"]["source"] == "inferred"
    second = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "改成500元以内")
    assert second.ui is not None and second.ui.shopping_context is not None
    assert second.ui.shopping_context["fields"]["budget"]["value"] == "500元以内"
    third = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "清空本次需求")
    assert third.ui is not None
    assert third.ui.shopping_context == {"fields": {}}
    await engine.dispose()


async def test_budget_scope_is_preserved_and_removed_with_budget():
    from app.services.dialogue.tools import ToolRegistry

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        registry = ToolRegistry()
        talk._register_shopping_context_tools(registry, OWNER, SESSION_ID, "总预算1200元")
        tool = registry.get_tool_by_name("commerce_update_shopping_context")
        assert tool is not None
        await tool.handler(
            {
                "budget_yuan": 1200,
                "changes": [
                    {
                        "key": "budget",
                        "value": "1200元",
                        "source": "explicit",
                        "evidence": "1200元",
                    },
                    {
                        "key": "budget_scope",
                        "value": "cart",
                        "source": "explicit",
                        "evidence": "总预算",
                    },
                ],
            }
        )
        context = await talk._shopping_context(OWNER, SESSION_ID)
        assert context["fields"]["budget_scope"]["value"] == "cart"
        assert context["budget_minor"] == 120000
        await tool.handler({"changes": [{"key": "budget", "value": None}]})
        cleared = await talk._shopping_context(OWNER, SESSION_ID)
        assert "budget_scope" not in cleared["fields"]
        assert "budget_minor" not in cleared
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    "failed, stalled",
    [
        (("get_product", {"sku_id": "not-displayed"}), False),
        (("discover_catalog", {"category_ids": ["not-listed"]}), False),
        (("update_cart_lines", {"purchase_id": "not-active", "lines": []}), True),
    ],
)
async def test_successful_search_after_a_refusal_distinguishes_reads_from_writes(failed, stalled):
    planner = RecordingPlanner([failed, ("search_products", {"query": "耳机"}), None])
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    try:
        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "帮我查查这款耳机的款式和价格")
        assert '"error"' in planner.calls[1]["messages"][-1]["content"]
        assert reply.ui is not None and reply.ui.stage == "shopping"
        assert any(b.items for b in reply.ui.blocks if isinstance(b, CatalogBlock))
        assert ("本次请求未推进" in reply.content) is stalled
    finally:
        await engine.dispose()


async def test_unresolved_comparison_warns_about_partial_results_without_a_transaction_warning():
    planner = RecordingPlanner(
        [
            ("search_products", {"query": "耳机"}),
            ("compare_products", {"sku_ids": ["missing", "missing2"], "attribute_keys": ["color"]}),
            None,
        ]
    )
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    try:
        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "搜搜耳机，比较一下颜色")
        assert reply.ui is not None and reply.ui.comparison is None
        assert any(b.items for b in reply.ui.blocks if isinstance(b, CatalogBlock))
        assert "部分商品信息暂时无法核实" in reply.content
        assert "本次请求未推进" not in reply.content
    finally:
        await engine.dispose()


async def test_candidate_history_refreshes_live_facts_in_original_order(monkeypatch):
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    purchase = await talk.purchases.start(OWNER)
    old = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
    block = next(block for block in old.blocks if isinstance(block, CatalogBlock))
    old_skus = [item.sku_id for item in block.items]
    assert len(old_skus) >= 2
    async with talk.coordinator.sessions() as db:
        db.add(
            Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": old.model_dump(mode="json")},
            )
        )
        await db.commit()
    current = await talk.purchases.status(OWNER, purchase.purchase_id)
    assert not any(isinstance(block, CatalogBlock) for block in current.blocks)
    original = talk.purchases.port.get_product

    async def changed_price(owner, sku):
        item = await original(owner, sku)
        return item.model_copy(update={"unit_price_minor": item.unit_price_minor + 100})

    monkeypatch.setattr(talk.purchases.port, "get_product", changed_price)
    restored = await talk.contextual_view(SESSION_ID, current, owner=OWNER)
    assert restored is not None
    result = next(block for block in restored.blocks if isinstance(block, CatalogBlock))
    assert [item.sku_id for item in result.items] == old_skus
    assert result.items[0].unit_price_minor == block.items[0].unit_price_minor + 100

    async def missing_item(owner, sku):
        if sku == old_skus[0]:
            raise ValueError("unavailable")
        return await original(owner, sku)

    monkeypatch.setattr(talk.purchases.port, "get_product", missing_item)
    restored = await talk.contextual_view(SESSION_ID, current, owner=OWNER)
    assert restored is not None
    assert not any(isinstance(block, CatalogBlock) for block in restored.blocks)
    await engine.dispose()


async def test_candidate_history_keeps_in_stock_alternatives_across_turns():
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        original = await talk.purchases.port.get_product(OWNER, "ANC-01")
        alternative = await talk.purchases.port.get_product(OWNER, "ANC-02")
        shown = purchase.model_copy(
            update={
                "blocks": [
                    CatalogBlock(items=[original], total_estimate=1),
                    CatalogBlock(items=[alternative], title="有货替代", total_estimate=1),
                ]
            }
        )
        async with talk.coordinator.sessions() as db:
            db.add(
                Message(
                    session_id=SESSION_ID,
                    role=MessageRole.ASSISTANT,
                    content="缺货和替代",
                    message_metadata={"commerce_ui": shown.model_dump(mode="json")},
                )
            )
            await db.commit()
        restored = await talk.contextual_view(SESSION_ID, purchase, owner=OWNER)
        assert restored is not None
        blocks = [block for block in restored.blocks if isinstance(block, CatalogBlock)]
        assert [[item.sku_id for item in block.items] for block in blocks] == [
            ["ANC-01"],
            ["ANC-02"],
        ]
        assert blocks[1].title == "有货替代"
    finally:
        await engine.dispose()


async def test_current_cart_retains_only_same_version_candidates():
    from app.models.schemas.commerce import CartLineSelection

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        found = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        first = next(b for b in found.blocks if isinstance(b, CatalogBlock)).items[0]
        cart = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [CartLineSelection(sku_id=first.sku_id, quantity=1)],
            purchase.version,
        )
        searched = await talk.purchases.search(OWNER, cart.purchase_id, "耳机", page_size=3)
        async with talk.coordinator.sessions() as db:
            db.add(
                Message(
                    session_id=SESSION_ID,
                    role=MessageRole.ASSISTANT,
                    content="候选",
                    message_metadata={"commerce_ui": searched.model_dump(mode="json")},
                )
            )
            await db.commit()
        current = await talk.purchases.status(OWNER, purchase.purchase_id)
        restored = await talk.contextual_view(SESSION_ID, current, owner=OWNER)
        assert restored and any(isinstance(b, CatalogBlock) for b in restored.blocks)
        changed = await talk.purchases.update_cart_lines(
            OWNER,
            purchase.purchase_id,
            [CartLineSelection(sku_id=first.sku_id, quantity=2)],
            current.version,
        )
        restored_changed = await talk.contextual_view(SESSION_ID, changed, owner=OWNER)
        assert restored_changed and not any(
            isinstance(b, CatalogBlock) for b in restored_changed.blocks
        )
    finally:
        await engine.dispose()


async def test_resumed_candidate_does_not_restore_stale_shopping_context():
    planner = RecordingPlanner(script=[None])
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    try:
        purchase = await talk.purchases.start(OWNER)
        old = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        old = old.model_copy(
            update={
                "shopping_context": {
                    "fields": {
                        "budget": {"value": "400元", "source": "explicit", "evidence": "400元"},
                    }
                }
            }
        )
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                "shopping_context": {
                    "fields": {
                        "budget": {"value": "500元", "source": "explicit", "evidence": "500元"},
                    }
                }
            }
            db.add(
                Message(
                    session_id=SESSION_ID,
                    role=MessageRole.ASSISTANT,
                    content="候选",
                    message_metadata={"commerce_ui": old.model_dump(mode="json")},
                )
            )
            await db.commit()
        current = await talk.purchases.status(OWNER, purchase.purchase_id)
        restored = await talk.contextual_view(SESSION_ID, current, owner=OWNER)
        assert restored is not None
        assert restored.shopping_context is None
        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "继续选购")
        assert reply.ui is not None and reply.ui.shopping_context is not None
        assert reply.ui.shopping_context["fields"]["budget"]["value"] == "500元"
        notes = [
            message["content"]
            for message in planner.calls[0]["messages"]
            if message["role"] == "system"
        ]
        task_note = next(note for note in notes if "Current shopping task" in note)
        assert "500元" in task_note
        assert "400元" not in task_note
    finally:
        await engine.dispose()


async def test_updating_a_need_retains_the_current_candidate_page():
    planner = RecordingPlanner(
        script=[
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "500元以内",
                            "source": "explicit",
                            "evidence": "500元以内",
                        }
                    ]
                },
            ),
            None,
        ]
    )
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    try:
        purchase = await talk.purchases.start(OWNER)
        old = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        expected = next(block for block in old.blocks if isinstance(block, CatalogBlock))
        async with talk.coordinator.sessions() as db:
            db.add(
                Message(
                    session_id=SESSION_ID,
                    role=MessageRole.ASSISTANT,
                    content="候选",
                    message_metadata={"commerce_ui": old.model_dump(mode="json")},
                )
            )
            await db.commit()
        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "预算改成500元以内")
        assert reply.ui is not None
        shown = next(block for block in reply.ui.blocks if isinstance(block, CatalogBlock))
        assert [item.sku_id for item in shown.items] == [item.sku_id for item in expected.items]
        assert reply.ui.shopping_context is not None
        assert reply.ui.shopping_context["fields"]["budget"]["value"] == "500元以内"
    finally:
        await engine.dispose()


async def test_resuming_comparison_refreshes_prices_and_attributes(monkeypatch):
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        old = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        candidates = next(block.items for block in old.blocks if isinstance(block, CatalogBlock))
        chosen = candidates[:2]
        comparison = ProductComparison.model_validate(
            {
                "items": [
                    {
                        "sku_id": item.sku_id,
                        "name": item.name,
                        "unit_price_minor": item.unit_price_minor,
                        "currency": "CNY",
                        "attributes": [],
                        "unknown": ["续航"],
                    }
                    for item in chosen
                ]
            }
        )
        bundles = build_bundle_options(
            chosen,
            [
                {
                    "label": "方案",
                    "lines": [{"sku_id": item.sku_id, "quantity": 1} for item in chosen],
                }
            ],
            100000,
        )
        old = old.model_copy(update={"comparison": comparison, "bundles": bundles})
        async with talk.coordinator.sessions() as db:
            db.add(
                Message(
                    session_id=SESSION_ID,
                    role=MessageRole.ASSISTANT,
                    content="比较",
                    message_metadata={"commerce_ui": old.model_dump(mode="json")},
                )
            )
            await db.commit()
        original = talk.purchases.port.get_product

        async def changed(owner, sku):
            item = await original(owner, sku)
            return item.model_copy(
                update={
                    "unit_price_minor": item.unit_price_minor + 100,
                    "attributes": {**item.attributes, "续航": "20小时"},
                }
            )

        monkeypatch.setattr(talk.purchases.port, "get_product", changed)
        current = await talk.purchases.status(OWNER, purchase.purchase_id)
        restored = await talk.contextual_view(SESSION_ID, current, owner=OWNER)
        assert restored is not None
        assert restored.comparison is not None
        first = restored.comparison.items[0]
        assert first.unit_price_minor == chosen[0].unit_price_minor + 100
        assert [(field.name, field.value) for field in first.attributes] == [("续航", "20小时")]
        assert first.unknown == []
        assert restored.bundles[0].total_minor == bundles[0].total_minor + 200
        assert restored.bundles[0].budget_minor == 100000
    finally:
        await engine.dispose()


async def test_resuming_candidates_rechecks_requirements_against_live_attributes(monkeypatch):
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        purchase = await talk.purchases.start(OWNER)
        old = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=2)
        catalog = next(block for block in old.blocks if isinstance(block, CatalogBlock))
        conditions = [
            RequirementCondition(
                attribute="降噪",
                expected="主动降噪",
                evidence="主动降噪",
                allowed_values=["主动降噪"],
                scope_sku_id=item.sku_id,
                scope_goal_evidence="",
            )
            for item in catalog.items[:2]
        ]
        prior = [
            catalog.items[0].model_copy(
                update={
                    "attributes": {"降噪": "主动降噪"},
                    "requirement_conditions": [conditions[0]],
                }
            ),
            catalog.items[1].model_copy(
                update={
                    "attributes": {"降噪": "无降噪"},
                    "requirement_conditions": [conditions[1]],
                    "requirement_conflicts": [
                        RequirementConflict(
                            attribute="降噪",
                            expected="主动降噪",
                            actual="无降噪",
                            evidence="主动降噪",
                            allowed_values=["主动降噪"],
                            scope_sku_id=catalog.items[1].sku_id,
                            scope_goal_evidence="",
                        )
                    ],
                }
            ),
        ]
        old = old.model_copy(update={"blocks": [catalog.model_copy(update={"items": prior})]})
        async with talk.coordinator.sessions() as db:
            db.add(
                Message(
                    session_id=SESSION_ID,
                    role=MessageRole.ASSISTANT,
                    content="比较",
                    message_metadata={"commerce_ui": old.model_dump(mode="json")},
                )
            )
            await db.commit()
        original = talk.purchases.port.get_product

        async def changed(owner, sku):
            item = await original(owner, sku)
            value = "被动降噪" if sku == prior[0].sku_id else "主动降噪"
            return item.model_copy(update={"attributes": {"降噪": value}})

        async def context(owner, session_id):
            return {
                "fields": {
                    "must_have": {"source": "explicit", "evidence": "主动降噪", "value": "主动降噪"}
                }
            }

        monkeypatch.setattr(talk.purchases.port, "get_product", changed)
        monkeypatch.setattr(talk, "_shopping_context", context)
        current = await talk.purchases.status(OWNER, purchase.purchase_id)
        restored = await talk.contextual_view(SESSION_ID, current, owner=OWNER)
        assert restored is not None
        items = next(block.items for block in restored.blocks if isinstance(block, CatalogBlock))
        assert items[0].requirement_conflicts[0].actual == "被动降噪"
        assert not items[1].requirement_conflicts
        assert all(
            item.requirement_conditions == [condition]
            for item, condition in zip(items, conditions, strict=True)
        )
    finally:
        await engine.dispose()


async def test_bundle_survives_next_turn_and_can_be_selected():
    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            ("search_products", {"query": "键盘"}),
            (
                "build_bundles",
                {
                    "budget_yuan": 1000,
                    "options": [
                        {
                            "label": "办公组合",
                            "lines": [
                                {"sku_id": "ANC-02", "quantity": 1},
                                {"sku_id": "KEY-01", "quantity": 1},
                            ],
                        }
                    ],
                },
            ),
            None,
        ]
    )
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        first = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "一千以内配耳机和键盘")
        assert first.ui is not None and first.ui.bundles
        version = first.ui.version
        second = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "再介绍一下这个方案")
        assert second.ui is not None and second.ui.bundles
        assert [line.sku_id for line in second.ui.bundles[0].lines] == ["ANC-02", "KEY-01"]
        assert second.ui.bundles[0].total_minor == 50300
        planner.script = [
            (
                "update_cart_lines",
                {
                    "expected_version": version,
                    "lines": [
                        {"sku_id": "ANC-02", "quantity": 1},
                        {"sku_id": "KEY-01", "quantity": 1},
                    ],
                },
            ),
            None,
        ]
        selected = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "我选择这个方案，请加购物车")
        assert selected.ui is not None and selected.ui.stage == "cart"
        from app.models.schemas.commerce import CartBlock

        cart = next(block.cart for block in selected.ui.blocks if isinstance(block, CartBlock))
        assert [line.sku_id for line in cart.lines] == ["ANC-02", "KEY-01"]
    finally:
        await engine.dispose()


async def test_bundle_tracks_context_changes_even_after_build_and_after_refresh():
    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            ("search_products", {"query": "键盘"}),
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "1000",
                            "source": "explicit",
                            "evidence": "1000",
                        }
                    ]
                },
            ),
            (
                "build_bundles",
                {
                    "budget_yuan": 1000,
                    "options": [
                        {
                            "label": "组合",
                            "lines": [
                                {"sku_id": "ANC-02", "quantity": 1},
                                {"sku_id": "KEY-01", "quantity": 1},
                            ],
                        }
                    ],
                },
            ),
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "500",
                            "source": "explicit",
                            "evidence": "500",
                        }
                    ]
                },
            ),
            None,
        ]
    )
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        first = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "先按1000，再改500")
        assert first.ui is not None
        assert first.ui.bundles and first.ui.bundles_stale is True
        assert first.ui.bundles_context is not None and first.ui.shopping_context is not None
        assert first.ui.bundles_context["fields"]["budget"]["value"] == "1000"
        assert first.ui.shopping_context["fields"]["budget"]["value"] == "500"
        second = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "继续")
        assert second.ui is not None
        assert second.ui.bundles and second.ui.bundles_stale is True
        assert any(
            "previous bundle was built for different shopping needs" in message["content"]
            for message in planner.calls[-1]["messages"]
            if message["role"] == "system"
        )
        planner.script = [
            (
                "build_bundles",
                {
                    "budget_yuan": 500,
                    "options": [
                        {
                            "label": "重新核算",
                            "lines": [
                                {"sku_id": "ANC-02", "quantity": 1},
                                {"sku_id": "KEY-01", "quantity": 1},
                            ],
                        }
                    ],
                },
            ),
            None,
        ]
        rebuilt = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "重新核算")
        assert rebuilt.ui is not None
        assert rebuilt.ui.bundles and rebuilt.ui.bundles_stale is False
        assert rebuilt.ui.bundles[0].within_budget is False
        planner.script = [
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "500",
                            "source": "explicit",
                            "evidence": "500元",
                        }
                    ]
                },
            ),
            None,
        ]
        same_value = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "预算是500元")
        assert same_value.ui is not None
        assert same_value.ui.bundles and same_value.ui.bundles_stale is False
        restored = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "继续")
        assert restored.ui is not None
        assert restored.ui.bundles and restored.ui.bundles_stale is False
        planner.script = [("update_shopping_context", {"clear": True}), None]
        cleared = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "清空需求")
        assert cleared.ui is not None
        assert cleared.ui.shopping_context == {"fields": {}}
        assert cleared.ui.bundles and cleared.ui.bundles_stale is True
    finally:
        await engine.dispose()


async def test_inference_cannot_replace_explicit_and_unverified_evidence_is_inferred():
    planner = RecordingPlanner(
        script=[
            (
                "update_shopping_context",
                {
                    "changes": [
                        {"key": "budget", "value": "400", "source": "explicit", "evidence": "400"},
                        {
                            "key": "goal",
                            "value": "gift",
                            "source": "explicit",
                            "evidence": "not in message",
                        },
                    ]
                },
            ),
            None,
            (
                "update_shopping_context",
                {
                    "changes": [
                        {
                            "key": "budget",
                            "value": "800",
                            "source": "inferred",
                            "evidence": "也可以",
                        },
                    ]
                },
            ),
            None,
            ("update_shopping_context", {"changes": [{"key": "budget", "value": None}]}),
            None,
        ]
    )
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    first = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "预算400")
    assert first.ui is not None and first.ui.shopping_context is not None
    assert first.ui.shopping_context["fields"]["goal"]["source"] == "inferred"
    second = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "也可以")
    assert second.ui is not None and second.ui.shopping_context is not None
    assert second.ui.shopping_context["fields"]["budget"]["value"] == "400"
    third = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "不要预算限制")
    assert third.ui is not None and third.ui.shopping_context is not None
    assert "budget" not in third.ui.shopping_context["fields"]
    await engine.dispose()


async def test_explicit_free_text_field_must_be_verbatim_user_wording():
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        from app.services.dialogue.tools import ToolRegistry

        registry = ToolRegistry()
        talk._register_shopping_context_tools(registry, OWNER, SESSION_ID, "我想买一副耳机")
        tool = registry.get_tool_by_name("commerce_update_shopping_context")
        assert tool is not None
        result = await tool.handler(
            {
                "changes": [
                    {
                        "key": "goal",
                        "value": "buy headphones as a gift",
                        "source": "explicit",
                        "evidence": "buy headphones",
                    }
                ]
            }
        )
        # The excerpt exists, but "as a gift" is the model's addition: the
        # field may not be recorded as an explicit visitor statement.
        assert result["shopping_context"]["fields"]["goal"]["source"] == "inferred"
    finally:
        await engine.dispose()


async def test_explicit_free_text_field_verbatim_in_message_stays_explicit():
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        from app.services.dialogue.tools import ToolRegistry

        registry = ToolRegistry()
        talk._register_shopping_context_tools(registry, OWNER, SESSION_ID, "买耳机 送礼")
        tool = registry.get_tool_by_name("commerce_update_shopping_context")
        assert tool is not None
        result = await tool.handler(
            {
                "changes": [
                    {
                        "key": "goal",
                        "value": "买耳机 送礼",
                        "source": "explicit",
                        "evidence": "买耳机",
                    }
                ]
            }
        )
        assert result["shopping_context"]["fields"]["goal"]["source"] == "explicit"
    finally:
        await engine.dispose()


async def test_paid_order_status_question_keeps_planner_answer_before_facts():
    from app.tests.unit.services.commerce.test_refund_and_listing import paid_journey

    planner = RecordingPlanner(script=[("get_order_timeline", {"purchase_id": "pending"}), None])
    talk, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    try:
        paid = await paid_journey(talk.purchases, OWNER)
        planner.script = [("get_order_timeline", {"purchase_id": paid.purchase_id}), None]
        planner.calls.clear()

        reply = await talk.respond(OWNER, SESSION_ID, SESSION_KEY, "我的订单现在什么状态？")

        # The planner's answer is kept, ahead of the authoritative order facts.
        assert reply.content.startswith("回答（以下订单事实为准）：好的，已了解。")
        assert reply.content.count("好的，已了解。") == 1
        body = reply.content.split("\n\n", 1)[1]
        assert "模拟付款已确认" in body
    finally:
        await engine.dispose()
