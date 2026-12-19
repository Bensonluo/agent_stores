"""Validate an explicitly selected product against the last displayed snapshot."""

from contextlib import suppress
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from app.core.exceptions import ConflictError, ValidationError
from app.models.database.message import Message
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import CartBlock, CatalogBlock, CatalogItem, CommerceView
from app.services.commerce.bundles import build_bundle_options, shopping_budget

if TYPE_CHECKING:
    from app.services.commerce.conversation import CommerceConversation


async def latest_shopping_snapshot(conversation: "CommerceConversation", session_id: int) -> tuple[int | None, CommerceView | None]:
    async with conversation.coordinator.sessions() as db:
        rows = (await db.scalars(
            select(Message).where(Message.session_id == session_id, Message.role == MessageRole.ASSISTANT)
            .order_by(Message.id.desc()).limit(100)
        )).all()
    for row in rows:
        raw = (row.message_metadata or {}).get("commerce_ui")
        if isinstance(raw, dict):
            with suppress(ValueError):
                return row.id, CommerceView.model_validate(raw)
            return row.id, None
    return None, None


async def validate_displayed_items(
    conversation: "CommerceConversation", owner: int, session_id: int,
    current: CommerceView | None, action: dict[str, Any], skus: list[str],
) -> list[CatalogItem]:
    if current is None or current.stage not in {"shopping", "cart", "quoted"}:
        raise ConflictError("当前购买状态已变化，请重新选购。")
    previous_id, previous = await latest_shopping_snapshot(conversation, session_id)
    if (
        previous is None or previous_id != action.get("message_id")
        or current.purchase_id != action.get("purchase_id")
        or previous.purchase_id != current.purchase_id
        or previous.version != action.get("version")
        or current.version != action.get("version")
    ):
        raise ConflictError("商品或购物车已变化，请重新查看。")
    shown = {
        item.sku_id for block in previous.blocks if isinstance(block, CatalogBlock)
        for item in block.items
    }
    if not skus or len(skus) > 3 or len(set(skus)) != len(skus) or any(sku not in shown for sku in skus):
        raise ValidationError("请选择当前展示的商品。")
    items = [await conversation.purchases.port.get_product(owner, sku) for sku in skus]
    if any(item.sku_id != sku for item, sku in zip(items, skus, strict=True)):
        raise ValidationError("商品资料不可用，请重新查看。")
    return items


async def preview_single_item(
    conversation: "CommerceConversation", owner: int, session_id: int,
    current: CommerceView | None, action: dict[str, Any],
) -> CommerceView:
    """Prepare one read-only option, with no cart write or implicit purchase."""
    sku, quantity = action.get("sku_id"), action.get("quantity")
    if not isinstance(sku, str) or type(quantity) is not int or not 1 <= quantity <= 50:
        raise ValidationError("请选择商品和正整数数量。")
    item = (await validate_displayed_items(conversation, owner, session_id, current, action, [sku]))[0]
    assert current is not None
    cart = next((block.cart for block in current.blocks if isinstance(block, CartBlock)), None)
    context = await conversation._shopping_context(owner, session_id)
    budget, scope = shopping_budget(context)
    if budget is None:
        # Existing historical shopping contexts predate the typed budget field;
        # a matching, unexpired prior option supplies the same known amount.
        from app.services.commerce.conversation import _same_shopping_needs

        _, previous = await latest_shopping_snapshot(conversation, session_id)
        if previous and previous.bundles and _same_shopping_needs(previous.bundles_context, context):
            budget = previous.bundles[0].budget_minor
    options = build_bundle_options(
        [item], [{"label": item.name, "lines": [{"sku_id": sku, "quantity": quantity}]}],
        budget, cart=cart, include_cart_preview=True, budget_scope=scope,
    )
    return current.model_copy(update={
        "blocks": [CatalogBlock(items=[item], total_estimate=1),
                   *[block for block in current.blocks if not isinstance(block, CatalogBlock)]],
        "bundles": options, "bundles_context": context, "bundles_stale": False,
        "comparison": None,
    })
