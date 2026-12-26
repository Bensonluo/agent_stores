"""Handle the shopping panel's explicit add-combination action."""

import re
from contextlib import suppress
from typing import TYPE_CHECKING

from sqlalchemy import select

from app.core.exceptions import ConflictError, ValidationError
from app.models.database.message import Message
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import CartBlock, CommerceView
from app.services.commerce.bundles import require_bundle_budget
from app.services.commerce.cart_changes import CartEdit, calculate_cart_changes

if TYPE_CHECKING:
    from app.services.commerce.conversation import CommerceConversation

_ACTION = re.compile(
    r"^(?:请将方案 ([1-3]) 加入购物车（方案凭据 (\d{1,16})，版本 (\d{1,10})）|Add combination ([1-3]) to cart \(snapshot (\d{1,16}), version (\d{1,10})\))$"
)


def parse_bundle_action(message: str) -> tuple[int, int, int] | None:
    match = _ACTION.fullmatch(message)
    if not match:
        return None
    return (
        int(match.group(1) or match.group(4)) - 1,
        int(match.group(2) or match.group(5)),
        int(match.group(3) or match.group(6)),
    )


async def add_displayed_bundle(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    current: CommerceView | None,
    action: tuple[int, int, int],
    *,
    purchase_id: str | None = None,
) -> CommerceView:
    """Merge an explicitly chosen saved preview against the current cart."""
    index, message_id, version = action
    async with conversation.coordinator.sessions() as db:
        rows = (
            await db.scalars(
                select(Message)
                .where(Message.session_id == session_id, Message.role == MessageRole.ASSISTANT)
                .order_by(Message.id.desc())
                .limit(100)
            )
        ).all()
    previous = None
    previous_id = None
    for row in rows:
        raw = (row.message_metadata or {}).get("commerce_ui")
        if isinstance(raw, dict):
            previous_id = row.id
            with suppress(ValueError):
                previous = CommerceView.model_validate(raw)
            break
    if (
        current is None
        or previous is None
        or previous_id != message_id
        or current.purchase_id != previous.purchase_id
        or (purchase_id is not None and current.purchase_id != purchase_id)
        or current.version != version
        or previous.version != version
        or current.stage not in {"shopping", "cart", "quoted"}
        or not 0 <= index < len(previous.bundles)
    ):
        raise ConflictError("方案或购物车已变化，请重新核算后再加入。")
    from app.services.commerce.conversation import _same_shopping_needs

    context = await conversation._shopping_context(owner, session_id)
    if not _same_shopping_needs(previous.bundles_context, context):
        raise ConflictError("选购需求已变化，请重新核算方案。")
    if previous.bundles_stale or current.bundles_stale:
        raise ConflictError("方案或商品信息已变化，请重新核算后再加入。")
    bundle = previous.bundles[index]
    if any(not line.orderable for line in bundle.lines):
        raise ValidationError("方案中的商品当前不可用，请调整后重新核算。")
    cart = next((block.cart for block in current.blocks if isinstance(block, CartBlock)), None)
    facts = {
        line.sku_id: await conversation.purchases.port.get_product(owner, line.sku_id)
        for line in bundle.lines
    }
    if any(facts[line.sku_id].unit_price_minor != line.unit_price_minor for line in bundle.lines):
        raise ConflictError("方案价格已变化，请重新核算。")
    # Older saved previews may lack attribute snapshots altogether. Compare
    # only facts actually captured in the preview, so newly supplied details
    # do not make a previously unknown specification look like a change.
    if any(
        any(
            facts[line.sku_id].attributes.get(key) != value
            for key, value in line.attributes.items()
        )
        for line in bundle.lines
    ):
        raise ConflictError("方案商品规格已变化，请重新核算。")
    from app.services.commerce.policy_applicability import require_supported_additions

    await require_supported_additions(
        conversation, owner, session_id, current.purchase_id, current.version, list(facts)
    )
    changes = calculate_cart_changes(
        cart,
        [CartEdit("add", line.sku_id, line.quantity) for line in bundle.lines],
        facts,
        # The existing provider write remains the final authority and preserves
        # its established failed-stage response for a limit or stock conflict.
        validate_availability=False,
    )
    preview = bundle.cart_preview
    if preview and (changes.before_minor, changes.delta_minor, changes.after_minor) != (
        preview.before_minor,
        preview.delta_minor,
        preview.after_minor,
    ):
        raise ConflictError("方案或购物车金额已变化，请重新核算。")
    require_bundle_budget(bundle, changes.after_minor)
    return await conversation.purchases.update_cart_lines(
        owner, current.purchase_id, changes.lines, version
    )
