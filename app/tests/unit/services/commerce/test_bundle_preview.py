"""A bundle preview resolves only visible facts and never changes the cart."""

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.core.exceptions import ValidationError
from app.models.schemas.commerce import CatalogBlock, CatalogItem, CommerceView
from app.services.commerce.bundles import build_bundle_options
from app.services.commerce.tools import create_commerce_tools


def item(sku: str, price: int, stock: int = 5) -> CatalogItem:
    return CatalogItem(
        product_id=sku,
        sku_id=sku,
        name=sku,
        description="demo",
        attributes={},
        unit_price_minor=price,
        available_quantity=stock,
        max_order_quantity=3,
    )


def test_bundle_totals_budget_and_stock_use_candidate_facts() -> None:
    bundles = build_bundle_options(
        [item("A", 129900), item("B", 39900, stock=1)],
        [
            {
                "label": "Office",
                "lines": [{"sku_id": "A", "quantity": 1}, {"sku_id": "B", "quantity": 2}],
                "missing": ["mouse"],
            }
        ],
        budget_minor=180000,
    )
    assert bundles[0].total_minor == 209700
    assert bundles[0].within_budget is False
    assert bundles[0].lines[1].orderable is False
    assert bundles[0].missing == ["mouse"]


@pytest.mark.parametrize(
    "monitor_query,keyboard_query", [("显示器", "键盘"), ("monitor", "keyboard")]
)
def test_welcome_office_bundle_has_available_catalog_candidates(
    monitor_query: str, keyboard_query: str
) -> None:
    catalog = VirtualCatalog()
    monitor = catalog.search(query=monitor_query, page_size=1).items[0]
    keyboard = catalog.search(query=keyboard_query, page_size=1).items[0]
    option = build_bundle_options(
        [monitor, keyboard],
        [
            {
                "label": "Office",
                "lines": [
                    {"sku_id": monitor.sku_id, "quantity": 1},
                    {"sku_id": keyboard.sku_id, "quantity": 1},
                ],
            }
        ],
        budget_minor=300_000,
    )[0]
    assert option.within_budget is True
    assert all(line.orderable for line in option.lines)


def test_bundle_rejects_unshown_or_duplicate_products() -> None:
    with pytest.raises(ValidationError, match="not among displayed candidates"):
        build_bundle_options(
            [item("A", 100)], [{"label": "x", "lines": [{"sku_id": "B", "quantity": 1}]}]
        )
    with pytest.raises(ValidationError, match="same SKU appears twice"):
        build_bundle_options(
            [item("A", 100)],
            [
                {
                    "label": "x",
                    "lines": [{"sku_id": "A", "quantity": 1}, {"sku_id": "A", "quantity": 1}],
                }
            ],
        )


def test_two_colors_of_same_model_are_valid_bundle_lines() -> None:
    black = item("BLACK", 21200).model_copy(update={"name": "Nova", "attributes": {"颜色": "黑色"}})
    white = item("WHITE", 21200).model_copy(update={"name": "Nova", "attributes": {"颜色": "白色"}})
    bundle = build_bundle_options(
        [black, white],
        [
            {
                "label": "黑白",
                "lines": [
                    {"sku_id": "BLACK", "quantity": 1},
                    {"sku_id": "WHITE", "quantity": 1},
                ],
            }
        ],
        budget_minor=50000,
    )[0]
    assert bundle.total_minor == 42400
    assert bundle.within_budget is True
    assert [line.attributes["颜色"] for line in bundle.lines] == ["黑色", "白色"]


async def test_bundle_tool_attaches_preview_without_a_purchase_write() -> None:
    view = CommerceView(
        purchase_id="p1",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item("A", 100), item("B", 250)])],
    )
    service = Mock()
    views = [view]
    registry = create_commerce_tools(service, 1, views, view)
    tool = registry.get_tool_by_name("commerce_build_bundles")
    assert tool is not None
    await tool.handler(
        {
            "budget_yuan": 5,
            "options": [
                {
                    "label": "Choice",
                    "lines": [
                        {"sku_id": "A", "quantity": 2},
                        {"sku_id": "B", "quantity": 1},
                    ],
                }
            ],
        }
    )
    assert views[-1].bundles[0].total_minor == 450
    assert views[-1].bundles[0].within_budget is True
    service.update_cart_lines.assert_not_called()


async def test_context_read_failure_does_not_publish_a_fresh_bundle() -> None:
    view = CommerceView(
        purchase_id="p1",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item("A", 100), item("B", 250)])],
    )
    views = [view]

    async def unavailable():
        raise RuntimeError("context unavailable")

    registry = create_commerce_tools(Mock(), 1, views, view, shopping_context_reader=unavailable)
    result = await registry.execute(
        "commerce:build_bundles",
        {
            "options": [
                {
                    "label": "Choice",
                    "lines": [
                        {"sku_id": "A", "quantity": 1},
                        {"sku_id": "B", "quantity": 1},
                    ],
                }
            ]
        },
    )
    assert not result.success
    assert len(views) == 1
    assert not views[0].bundles


async def test_comparison_tool_attaches_verified_facts_to_current_view() -> None:
    first = item("A", 100).model_copy(update={"attributes": {"连接": "蓝牙"}})
    second = item("B", 250)
    view = CommerceView(
        purchase_id="p1",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[first, second])],
    )
    views = [view]
    registry = create_commerce_tools(Mock(), 1, views, view)
    result = await registry.execute(
        "commerce:compare_products", {"sku_ids": ["A", "B"], "attribute_keys": ["连接"]}
    )
    assert result.success
    assert views[-1].comparison is not None
    assert views[-1].comparison.items[0].attributes[0].value == "蓝牙"
    assert views[-1].comparison.items[1].unknown == ["连接"]


async def test_agent_searches_two_categories_and_returns_server_calculated_bundle() -> None:
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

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
                            "label": "组合",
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
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    try:
        reply = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "耳机和键盘一千以内")
        assert reply.ui is not None
        assert reply.ui.bundles[0].total_minor == 50300
        assert reply.ui.bundles[0].within_budget is True
        assert reply.ui.stage == "shopping"
    finally:
        await engine.dispose()


async def test_bundle_selection_continues_to_payment_across_persisted_turns() -> None:
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            ("search_products", {"query": "键盘"}),
            (
                "compare_products",
                {"sku_ids": ["ANC-02", "KEY-01"], "attribute_keys": ["color", "layout"]},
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
            None,
        ]
    )
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        preview = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "耳机和键盘一千以内")
        assert preview.ui is not None and preview.ui.bundles[0].total_minor == 50300
        assert preview.ui.comparison is not None
        assert [item.sku_id for item in preview.ui.comparison.items] == ["ANC-02", "KEY-01"]
        assert preview.ui.stage == "shopping"
        assert preview.receipt is not None
        cart = await conversation.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            f"请将方案 1 加入购物车（方案凭据 {preview.receipt.message_id}，版本 {preview.ui.version}）",
        )
        assert cart.ui is not None and cart.ui.stage == "cart"
        quoted = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "结算")
        assert quoted.ui is not None and quoted.ui.stage == "quoted"
        assert quoted.ui.approval is not None and quoted.ui.approval.total_minor >= 50300
        order = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "确认下单")
        assert order.ui is not None and order.ui.stage == "awaiting_payment"
        paid = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "确认支付")
        assert paid.ui is not None and paid.ui.stage == "paid"
    finally:
        await engine.dispose()


async def test_panel_add_combination_merges_cart_and_replay_is_rejected() -> None:
    from app.models.schemas.commerce import CartBlock, CartLineSelection
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            ("search_products", {"query": "键盘"}),
            (
                "build_bundles",
                {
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
            ),
            None,
        ]
    )
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        current = await conversation.purchases.start(OWNER)
        await conversation.purchases.update_cart_lines(
            OWNER,
            current.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=1),
                CartLineSelection(sku_id="MAT-03", quantity=1),
            ],
            current.version,
        )
        preview = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "配一套耳机和键盘")
        assert preview.ui and preview.ui.bundles
        assert preview.receipt is not None
        message = f"请将方案 1 加入购物车（方案凭据 {preview.receipt.message_id}，版本 {preview.ui.version}）"
        result = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, message)
        assert result.ui and result.ui.stage == "cart"
        cart = next(b.cart for b in result.ui.blocks if isinstance(b, CartBlock))
        assert {line.sku_id: line.quantity for line in cart.lines} == {
            "ANC-02": 2,
            "KEY-01": 1,
            "MAT-03": 1,
        }
        replay = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, message)
        assert "变化" in replay.content
        latest = await conversation.purchases.active(OWNER)
        assert latest is not None and latest.version == result.ui.version
    finally:
        await engine.dispose()


async def test_panel_add_without_a_current_purchase_returns_a_useful_reply() -> None:
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    conversation, _, _, engine = await make_conversation(
        RecordingPlanner([]), price_watches_enabled=False
    )
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        reply = await conversation.respond(
            OWNER, SESSION_ID, SESSION_KEY, "请将方案 1 加入购物车（方案凭据 1，版本 0）"
        )
        assert "重新核算" in reply.content
        assert await conversation.purchases.active(OWNER) is None
    finally:
        await engine.dispose()


async def test_bundle_cannot_be_added_if_price_changed_without_purchase_version_change() -> None:
    from app.models.database.commerce import MockCommerceObject
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            (
                "build_bundles",
                {"options": [{"label": "组合", "lines": [{"sku_id": "ANC-02", "quantity": 1}]}]},
            ),
            None,
        ]
    )
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        preview = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "推荐耳机")
        assert preview.ui and preview.ui.bundles and preview.receipt
        from app.services.commerce.mock_port import MockCommercePort

        assert isinstance(conversation.purchases.port, MockCommercePort)
        async with conversation.purchases.port.sessions() as db, db.begin():
            row = await db.get(MockCommerceObject, "stock:ANC-02")
            assert row is not None
            row.payload = {**row.payload, "unit_price_minor": row.payload["unit_price_minor"] + 100}
        reply = await conversation.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            f"请将方案 1 加入购物车（方案凭据 {preview.receipt.message_id}，版本 {preview.ui.version}）",
        )
        assert "已变化" in reply.content
        current = await conversation.purchases.active(OWNER)
        assert current and current.version == preview.ui.version
    finally:
        await engine.dispose()


@pytest.mark.parametrize("legacy_snapshot", [False, True])
async def test_bundle_specification_changes_and_legacy_snapshots(
    monkeypatch, legacy_snapshot
) -> None:
    from copy import deepcopy

    from app.core.exceptions import ConflictError
    from app.models.database.message import Message
    from app.services.chat.persistence import ChatMessagePersister
    from app.services.commerce.bundle_action import add_displayed_bundle
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            (
                "build_bundles",
                {"options": [{"label": "组合", "lines": [{"sku_id": "ANC-02", "quantity": 1}]}]},
            ),
            None,
        ]
    )
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        preview = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "推荐耳机")
        assert preview.ui and preview.ui.bundles and preview.receipt
        if legacy_snapshot:
            async with conversation.coordinator.sessions() as db, db.begin():
                row = await db.get(Message, preview.receipt.message_id)
                assert row and row.message_metadata
                metadata = deepcopy(row.message_metadata)
                metadata["commerce_ui"]["bundles"][0]["lines"][0]["attributes"] = {}
                row.message_metadata = metadata
        current = await conversation.purchases.active(OWNER)
        assert current and current.version == preview.ui.version
        original = conversation.purchases.port.get_product

        async def changed(owner, sku):
            item = await original(owner, sku)
            assert item.attributes
            key = next(iter(item.attributes))
            return item.model_copy(update={"attributes": {**item.attributes, key: "规格已改变"}})

        monkeypatch.setattr(conversation.purchases.port, "get_product", changed)
        if legacy_snapshot:
            result = await add_displayed_bundle(
                conversation,
                OWNER,
                SESSION_ID,
                current,
                (0, preview.receipt.message_id, preview.ui.version),
            )
            assert result.stage == "cart"
        else:
            with pytest.raises(ConflictError, match="规格已变化"):
                await add_displayed_bundle(
                    conversation,
                    OWNER,
                    SESSION_ID,
                    current,
                    (0, preview.receipt.message_id, preview.ui.version),
                )
            latest = await conversation.purchases.active(OWNER)
            assert latest and latest.version == preview.ui.version
    finally:
        await engine.dispose()


async def test_support_answer_without_a_shopping_snapshot_does_not_invalidate_bundle() -> None:
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            (
                "build_bundles",
                {"options": [{"label": "组合", "lines": [{"sku_id": "ANC-02", "quantity": 1}]}]},
            ),
            None,
        ]
    )
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        preview = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "推荐耳机")
        assert preview.ui and preview.ui.bundles and preview.receipt
        await conversation.persister.persist_turn(
            SESSION_ID, OWNER, "退货运费谁承担", "请查看退货政策。", intent="support", metadata={}
        )
        reply = await conversation.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            f"请将方案 1 加入购物车（方案凭据 {preview.receipt.message_id}，版本 {preview.ui.version}）",
        )
        assert reply.ui and reply.ui.stage == "cart"
    finally:
        await engine.dispose()


async def test_panel_add_rejects_changed_needs_without_modifying_cart() -> None:
    from app.models.database.session import ChatSession
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            (
                "build_bundles",
                {"options": [{"label": "组合", "lines": [{"sku_id": "ANC-02", "quantity": 1}]}]},
            ),
            None,
        ]
    )
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        preview = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "推荐耳机")
        assert preview.ui and preview.ui.bundles
        async with conversation.coordinator.sessions() as db:
            session = await db.get(ChatSession, SESSION_ID)
            session.session_metadata = {
                "shopping_context": {
                    "fields": {
                        "budget": {"value": "100元", "source": "explicit", "evidence": "100元"}
                    }
                }
            }
            await db.commit()
        assert preview.receipt is not None
        result = await conversation.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            f"请将方案 1 加入购物车（方案凭据 {preview.receipt.message_id}，版本 {preview.ui.version}）",
        )
        assert "需求已变化" in result.content
        current = await conversation.purchases.active(OWNER)
        assert current and current.version == preview.ui.version
    finally:
        await engine.dispose()


async def test_old_panel_cannot_select_newer_bundle_at_same_version() -> None:
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    steps = [
        ("search_products", {"query": "耳机"}),
        (
            "build_bundles",
            {"options": [{"label": "方案", "lines": [{"sku_id": "ANC-02", "quantity": 1}]}]},
        ),
        None,
    ]
    conversation, _, _, engine = await make_conversation(
        RecordingPlanner(steps + steps), price_watches_enabled=False
    )
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        first = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "推荐耳机")
        second = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "换一个方案")
        assert first.ui and second.ui and first.receipt and second.receipt
        assert (
            first.ui.version == second.ui.version
            and first.receipt.message_id != second.receipt.message_id
        )
        old_action = (
            f"请将方案 1 加入购物车（方案凭据 {first.receipt.message_id}，版本 {first.ui.version}）"
        )
        reply = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, old_action)
        assert "变化" in reply.content
        current = await conversation.purchases.active(OWNER)
        assert current and current.version == first.ui.version
    finally:
        await engine.dispose()


async def test_panel_add_over_purchase_limit_keeps_original_cart() -> None:
    from app.models.schemas.commerce import CartBlock, CartLineSelection
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        OWNER,
        SESSION_ID,
        SESSION_KEY,
        RecordingPlanner,
        make_conversation,
    )

    planner = RecordingPlanner(
        script=[
            ("search_products", {"query": "耳机"}),
            (
                "build_bundles",
                {"options": [{"label": "方案", "lines": [{"sku_id": "ANC-02", "quantity": 1}]}]},
            ),
            None,
        ]
    )
    conversation, _, _, engine = await make_conversation(planner, price_watches_enabled=False)
    conversation.persister = ChatMessagePersister(conversation.coordinator.sessions)
    try:
        current = await conversation.purchases.start(OWNER)
        product = await conversation.purchases.port.get_product(OWNER, "ANC-02")
        limit = min(product.max_order_quantity, product.available_quantity)
        assert limit > 0
        await conversation.purchases.update_cart_lines(
            OWNER,
            current.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=limit),
                CartLineSelection(sku_id="MAT-03", quantity=1),
            ],
            current.version,
        )
        preview = await conversation.respond(OWNER, SESSION_ID, SESSION_KEY, "推荐耳机")
        assert preview.ui and preview.receipt
        reply = await conversation.respond(
            OWNER,
            SESSION_ID,
            SESSION_KEY,
            f"请将方案 1 加入购物车（方案凭据 {preview.receipt.message_id}，版本 {preview.ui.version}）",
        )
        latest = await conversation.purchases.status(OWNER, current.purchase_id)
        cart = next(b.cart for b in latest.blocks if isinstance(b, CartBlock))
        assert {line.sku_id: line.quantity for line in cart.lines} == {"ANC-02": limit, "MAT-03": 1}
        assert reply.ui is not None and reply.ui.stage == "failed"
        assert "原购物车仍然保留" in reply.content and "调整数量" in reply.content
        recovered = await conversation.purchases.update_cart_lines(
            OWNER,
            current.purchase_id,
            [
                CartLineSelection(sku_id="ANC-02", quantity=1),
                CartLineSelection(sku_id="MAT-03", quantity=1),
            ],
            latest.version,
        )
        assert recovered.stage == "cart"
        quote = await conversation.purchases.prepare_checkout(
            OWNER, current.purchase_id, recovered.version
        )
        assert quote.stage == "quoted"
    finally:
        await engine.dispose()
