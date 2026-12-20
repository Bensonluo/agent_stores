"""Known conflicts require review before a conversational cart addition."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import (
    CatalogBlock,
    CatalogItem,
    CommerceView,
    RequirementCondition,
)
from app.services.commerce.requirement_cart_guard import require_review_for_conflicting_additions
from app.services.commerce.tools import create_commerce_tools


@pytest.mark.parametrize(
    "actual,added,blocked",
    [
        ("无降噪", True, True),
        ("主动降噪", True, False),
        ("无降噪", False, False),
    ],
)
async def test_only_new_quantities_with_verified_live_conflicts_are_blocked(actual, added, blocked):
    condition = RequirementCondition(
        attribute="降噪",
        expected="主动降噪",
        evidence="必须主动降噪",
        allowed_values=["主动降噪"],
        scope_sku_id="A",
        scope_goal_evidence="",
    )
    item = CatalogItem(
        product_id="A",
        sku_id="A",
        name="耳机",
        description="",
        attributes={"降噪": "无降噪"},
        unit_price_minor=100,
        available_quantity=4,
        max_order_quantity=4,
        requirement_conditions=[condition],
    )
    live = item.model_copy(update={"attributes": {"降噪": actual}})
    service = SimpleNamespace(port=SimpleNamespace(get_product=AsyncMock(return_value=live)))
    view = CommerceView(
        purchase_id="p",
        version=1,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item], total_estimate=1)],
    )
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "必须主动降噪"}}}
    before, after = {"A": 1}, {"A": 2 if added else 1}
    if blocked:
        with pytest.raises(ValidationError, match="主动降噪.*无降噪"):
            await require_review_for_conflicting_additions(
                service, 1, view, [view], before, after, context
            )
    else:
        await require_review_for_conflicting_additions(
            service, 1, view, [view], before, after, context
        )


async def test_unknown_and_different_snapshot_do_not_invent_conflicts():
    item = CatalogItem(
        product_id="A",
        sku_id="A",
        name="耳机",
        description="",
        attributes={},
        unit_price_minor=100,
        available_quantity=4,
        max_order_quantity=4,
    )
    service = SimpleNamespace(port=SimpleNamespace(get_product=AsyncMock(return_value=item)))
    view = CommerceView(
        purchase_id="p",
        version=1,
        stage="cart",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item], total_estimate=1)],
    )
    stale = view.model_copy(update={"version": 0})
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "必须主动降噪"}}}
    await require_review_for_conflicting_additions(
        service, 1, view, [view, stale], {}, {"A": 1}, context
    )
    await require_review_for_conflicting_additions(service, 1, view, [stale], {}, {"A": 1}, context)
    service.port.get_product.assert_not_awaited()


@pytest.mark.parametrize("tool_name", ["commerce_edit_cart", "commerce_update_cart_lines"])
async def test_model_cart_tools_do_not_add_a_known_conflict(tool_name):
    condition = RequirementCondition(
        attribute="降噪",
        expected="主动降噪",
        evidence="必须主动降噪",
        allowed_values=["主动降噪"],
        scope_sku_id="A",
        scope_goal_evidence="",
    )
    item = CatalogItem(
        product_id="A",
        sku_id="A",
        name="耳机",
        description="",
        attributes={"降噪": "无降噪"},
        unit_price_minor=100,
        available_quantity=4,
        max_order_quantity=4,
        requirement_conditions=[condition],
    )
    view = CommerceView(
        purchase_id="p",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item], total_estimate=1)],
    )
    service = Mock()
    service.status = AsyncMock(return_value=view)
    service.update_cart_lines = AsyncMock(return_value=view)
    service.port.get_product = AsyncMock(return_value=item)
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "必须主动降噪"}}}
    registry = create_commerce_tools(
        service,
        1,
        [],
        view,
        user_message="把这款加到购物车",
        shopping_context_reader=AsyncMock(return_value=context),
    )
    tool = registry.get_tool_by_name(tool_name)
    assert tool is not None
    args = {"purchase_id": "p", "expected_version": 1}
    if tool_name == "commerce_edit_cart":
        args["edits"] = [{"operation": "add", "sku_id": "A", "quantity": 1}]
    else:
        args["lines"] = [{"sku_id": "A", "quantity": 1}]
    with pytest.raises(ValidationError, match="主动降噪.*无降噪"):
        await tool.handler(args)
    service.update_cart_lines.assert_not_awaited()
