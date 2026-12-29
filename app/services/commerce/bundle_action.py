"""Handle the shopping panel's explicit add-combination action."""

import re
from typing import TYPE_CHECKING

from app.core.exceptions import ConflictError, ValidationError
from app.models.schemas.commerce import BundleLine, CartBlock, CatalogItem, CommerceView
from app.services.commerce import supply
from app.services.commerce.bundles import build_bundle_options, require_bundle_budget
from app.services.commerce.cart_changes import CartEdit, calculate_cart_changes
from app.services.commerce.port import ProviderRejected, ProviderUnknown
from app.services.commerce.single_item_action import latest_shopping_snapshot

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


async def _verified_products(
    conversation: "CommerceConversation", owner: int, lines: list[BundleLine], *, advice: bool
) -> dict[str, CatalogItem]:
    """Check the same displayed facts at review time and again before adding."""
    facts = {}
    for line in lines:
        try:
            item = await conversation.purchases.port.get_product(owner, line.sku_id)
        except (ProviderRejected, ProviderUnknown) as exc:
            raise ConflictError("商品已下架或无法核实，请重新查询。") from exc
        if not supply.eligible(item):
            raise ConflictError("该方案包含其他货源商品，请切换货源后重新核对。")
        if item.unit_price_minor != line.unit_price_minor:
            raise ConflictError("方案价格已变化，请重新核算。")
        if item.sku_id != line.sku_id or (
            advice and (item.name != line.name or item.attributes != line.attributes)
        ):
            raise ConflictError("商品或店铺已变化，请重新核对。")
        # Older ordinary bundle previews only included a subset of attributes.
        if not advice and any(
            item.attributes.get(key) != value for key, value in line.attributes.items()
        ):
            raise ConflictError("方案商品规格已变化，请重新核算。")
        facts[line.sku_id] = item
    return facts


async def preview_advice(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    action: dict,
    *,
    english: bool,
) -> CommerceView:
    """Turn a visitor-picked subset of one current suggestion into a fresh estimate."""
    message_id, advice = await latest_shopping_snapshot(conversation, session_id)
    index = action["bundle_index"]
    if (
        advice is None
        or not advice.suggestion_only
        or message_id != action["message_id"]
        or advice.bundles_stale
        or not 0 <= index < len(advice.bundles)
    ):
        raise ConflictError("建议已变化，请重新查看当前方案。")
    option = advice.bundles[index]
    if not option.budget_minor or option.within_budget is not True or option.missing:
        raise ConflictError("建议或预算不完整，请先重新核算。")
    offered = {line.sku_id: line for line in option.lines}
    lines = action["lines"]
    skus = [line["sku_id"] for line in lines]
    if not skus or len(set(skus)) != len(skus) or not set(skus) <= offered.keys():
        raise ValidationError("请仅勾选当前方案中的商品。")
    facts = await _verified_products(
        conversation, owner, [offered[sku] for sku in skus], advice=True
    )

    active = await conversation.purchases.active(owner)
    if active and active.stage not in {"shopping", "cart"}:
        raise ConflictError("请先处理当前报价或待付款订单，再核对新的选购清单。")
    cart = (
        next((b.cart for b in active.blocks if isinstance(b, CartBlock)), None) if active else None
    )
    if cart and not all(supply.eligible(line) for line in cart.lines):
        raise ConflictError("已有购物车中包含其他货源，请切换货源或先调整购物车。")
    context = await conversation._shopping_context(owner, session_id)
    if context.get("policy_requirement"):
        raise ConflictError("请先重新核实当前商品的政策要求。")
    options = build_bundle_options(
        list(facts.values()),
        [{"label": "Your selection" if english else "你勾选的商品", "lines": lines}],
        option.budget_minor,
        cart=cart,
        include_cart_preview=True,
        # Advice prices the suggested items, not an earlier basket. Do not
        # assume the buyer wants to spend more than their stated budget.
        budget_scope="unknown" if cart else "added",
    )
    preview = options[0].cart_preview
    if not preview or not preview.orderable:
        raise ValidationError("合并后的商品数量超过库存或限购，请调整数量后重新核对。")
    require_bundle_budget(options[0], preview.after_minor)
    # Allocate an empty purchase handle only after the estimate passes. Never
    # silently adopt a cart created concurrently in a different conversation.
    if not active:
        active = await conversation.purchases.start(owner)
        if active.stage != "shopping" or any(isinstance(b, CartBlock) for b in active.blocks):
            raise ConflictError("购物车已变化，请重新核对。")
    return active.model_copy(
        update={
            "advice_preview": True,
            "blocks": [b for b in active.blocks if isinstance(b, CartBlock)],
            "bundles": options,
            "bundles_context": context,
            "approval": None,
        }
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
    previous_id, previous = await latest_shopping_snapshot(conversation, session_id)
    if (
        current is None
        or previous is None
        or previous.suggestion_only
        or (previous.advice_preview and purchase_id is None)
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
    if previous.advice_preview and cart and not all(supply.eligible(line) for line in cart.lines):
        raise ConflictError("已有购物车中包含其他货源，请切换货源或先调整购物车。")
    facts = await _verified_products(
        conversation, owner, bundle.lines, advice=previous.advice_preview
    )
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
        validate_availability=previous.advice_preview,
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
