"""Selections use the latest visible product and never mutate the cart."""

import pytest

from app.core.exceptions import ConflictError, ValidationError
from app.models.database.message import Message
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import CatalogBlock
from app.services.commerce.single_item_action import preview_single_item
from app.services.observability.trace_events import TraceEvent
from app.tests.unit.services.commerce.test_watch_preference_wiring import (
    OWNER,
    SESSION_ID,
    SESSION_KEY,
    RecordingPlanner,
    make_conversation,
)


async def test_single_item_preview_binds_latest_visible_message_and_version():
    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        current = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, current.purchase_id, "耳机", page_size=3)
        sku = (
            next(block for block in shown.blocks if isinstance(block, CatalogBlock)).items[0].sku_id
        )
        async with talk.coordinator.sessions() as db:
            message = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(message)
            await db.commit()
            message_id = message.id
        action = {
            "message_id": message_id,
            "purchase_id": current.purchase_id,
            "version": current.version,
            "sku_id": sku,
            "quantity": 1,
        }
        preview = await preview_single_item(talk, OWNER, SESSION_ID, current, action)
        assert preview.bundles[0].lines[0].sku_id == sku
        assert preview.bundles[0].cart_preview is not None
        assert (await talk.purchases.status(OWNER, current.purchase_id)).version == current.version
        with pytest.raises(ConflictError):
            await preview_single_item(
                talk, OWNER, SESSION_ID, current, {**action, "message_id": message_id + 1}
            )
        with pytest.raises(ValidationError):
            await preview_single_item(
                talk, OWNER, SESSION_ID, current, {**action, "sku_id": "NOT-SHOWN"}
            )
    finally:
        await engine.dispose()


async def test_conversation_preview_emits_trace_and_creates_no_cart_write():
    from app.services.chat.persistence import ChatMessagePersister

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        current = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, current.purchase_id, "耳机", page_size=3)
        sku = (
            next(block for block in shown.blocks if isinstance(block, CatalogBlock)).items[0].sku_id
        )
        async with talk.coordinator.sessions() as db:
            message = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(message)
            await db.commit()
            message_id = message.id
        action = {
            "action": "preview_single",
            "message_id": message_id,
            "purchase_id": current.purchase_id,
            "version": current.version,
            "sku_id": sku,
            "quantity": 1,
        }
        traces: list[TraceEvent] = []
        reply = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "试算这款",
            on_trace=traces.append,
            shopping_action=action,
        )
        assert reply.ui and reply.ui.bundles[0].lines[0].sku_id == sku
        assert "尚未加入" in reply.content
        assert any(event.stage == "cs.preview" and event.status == "end" for event in traces)
        assert (await talk.purchases.status(OWNER, current.purchase_id)).version == current.version
    finally:
        await engine.dispose()


async def test_compare_selected_items_uses_model_chosen_axes_without_cart_change():
    from app.services.chat.persistence import ChatMessagePersister

    planner = RecordingPlanner(script=[])
    talk, _, _, engine = await make_conversation(planner)
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        current = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, current.purchase_id, "耳机", page_size=3)
        skus = [
            item.sku_id
            for item in next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[:2]
        ]
        async with talk.coordinator.sessions() as db:
            message = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(message)
            await db.commit()
            message_id = message.id
        planner.script = [("compare_products", {"sku_ids": skus, "attribute_keys": ["连接"]}), None]
        traces: list[TraceEvent] = []
        action = {
            "action": "compare_items",
            "message_id": message_id,
            "purchase_id": current.purchase_id,
            "version": current.version,
            "sku_ids": skus,
        }
        reply = await talk.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            "比较这些商品",
            on_trace=traces.append,
            shopping_action=action,
        )
        assert reply.ui and reply.ui.comparison
        assert [item.sku_id for item in reply.ui.comparison.items] == skus
        assert any(event.stage == "cs.selection" and event.status == "end" for event in traces)
        assert (await talk.purchases.status(OWNER, current.purchase_id)).version == current.version
    finally:
        await engine.dispose()


async def test_compare_tool_cannot_substitute_or_omit_selected_products():
    from datetime import UTC, datetime
    from unittest.mock import Mock

    from app.models.schemas.commerce import CatalogItem, CommerceView
    from app.services.commerce.tools import create_commerce_tools

    items = [
        CatalogItem(
            product_id=sku,
            sku_id=sku,
            name=sku,
            description="",
            attributes={"x": "y"},
            unit_price_minor=100,
            available_quantity=2,
            max_order_quantity=2,
        )
        for sku in ("A", "B", "C")
    ]
    view = CommerceView(
        purchase_id="p",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=items)],
    )
    registry = create_commerce_tools(Mock(), 1, [], view, allowed_comparison_skus={"A", "B"})
    tool = registry.get_tool_by_name("commerce_compare_products")
    assert tool is not None
    with pytest.raises(ValidationError):
        await tool.handler({"sku_ids": ["A", "C"], "attribute_keys": ["x"]})
    comparison = await tool.handler({"sku_ids": ["A", "B"], "attribute_keys": ["x"]})
    assert comparison["source"] == "provider-data"


async def test_single_preview_checks_retained_budget_before_typed_add():
    from app.models.database.session import ChatSession
    from app.services.chat.persistence import ChatMessagePersister

    talk, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        purchase = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        item = next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[0]
        context = {
            "fields": {
                "budget": {"value": "10元", "source": "explicit", "evidence": "10元"},
                "budget_scope": {"value": "added", "source": "explicit", "evidence": "新增"},
            },
            "budget_minor": 1000,
        }
        async with talk.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                **(session.session_metadata or {}),
                "shopping_context": context,
            }
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        action = {
            "action": "preview_single",
            "purchase_id": purchase.purchase_id,
            "message_id": message_id,
            "version": purchase.version,
            "sku_id": item.sku_id,
            "quantity": 1,
        }
        preview = await talk.respond(
            OWNER, SESSION_ID, SESSION_KEY, "试算一件", shopping_action=action
        )
        assert preview.ui is not None and preview.receipt is not None
        option = preview.ui.bundles[0]
        assert option.cart_preview is not None
        assert option.budget_minor == 1000 and option.cart_preview.scope == "added"
        assert option.cart_preview.remaining_minor == 1000 - option.total_minor < 0
        add = {
            "action": "add_bundle",
            "purchase_id": purchase.purchase_id,
            "message_id": preview.receipt.message_id,
            "version": purchase.version,
            "bundle_index": 0,
        }
        rejected = await talk.respond(
            OWNER, SESSION_ID, SESSION_KEY, "加入购物车", shopping_action=add
        )
        assert "超出预算" in rejected.content
        assert (
            await talk.purchases.status(OWNER, purchase.purchase_id)
        ).version == purchase.version
    finally:
        await engine.dispose()


async def test_explicit_compare_button_cannot_mutate_cart_even_if_model_calls_write_tool():
    from app.services.chat.persistence import ChatMessagePersister

    planner = RecordingPlanner(script=[])
    talk, _, _, engine = await make_conversation(planner)
    talk.persister = ChatMessagePersister(talk.coordinator.sessions)
    try:
        purchase = await talk.purchases.start(OWNER)
        shown = await talk.purchases.search(OWNER, purchase.purchase_id, "耳机", page_size=3)
        skus = [
            item.sku_id
            for item in next(b for b in shown.blocks if isinstance(b, CatalogBlock)).items[:2]
        ]
        async with talk.coordinator.sessions() as db:
            row = Message(
                session_id=SESSION_ID,
                role=MessageRole.ASSISTANT,
                content="候选",
                message_metadata={"commerce_ui": shown.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            message_id = row.id
        planner.script = [
            (
                "update_cart_lines",
                {
                    "purchase_id": purchase.purchase_id,
                    "expected_version": purchase.version,
                    "lines": [{"sku_id": skus[0], "quantity": 1}],
                },
            ),
            ("compare_products", {"sku_ids": skus, "attribute_keys": ["连接"]}),
            None,
        ]
        action = {
            "action": "compare_items",
            "purchase_id": purchase.purchase_id,
            "message_id": message_id,
            "version": purchase.version,
            "sku_ids": skus,
        }
        reply = await talk.respond(
            OWNER, SESSION_ID, SESSION_KEY, "比较选中的商品", shopping_action=action
        )
        assert reply.ui is not None and reply.ui.comparison is not None
        assert all(call["tool_names"] == ["commerce_compare_products"] for call in planner.calls)
        assert (
            await talk.purchases.status(OWNER, purchase.purchase_id)
        ).version == purchase.version
    finally:
        await engine.dispose()
