"""Preview and explicitly apply one cart-line replacement."""

from typing import TYPE_CHECKING, Any

from app.core.exceptions import ConflictError, ValidationError
from app.models.schemas.commerce import (
    CartBlock,
    CartPreview,
    CartPreviewLine,
    CatalogBlock,
    CommerceView,
    ReplacementPreview,
)
from app.services.commerce.bundles import (
    build_bundle_options,
    require_budget_amounts,
    shopping_budget,
)
from app.services.commerce.cart_changes import CartEdit, calculate_cart_changes
from app.services.commerce.single_item_action import (
    carry_requirement_conflicts,
    latest_shopping_snapshot,
    validate_displayed_items,
)

if TYPE_CHECKING:
    from app.services.commerce.conversation import CommerceConversation


async def preview_bundle_replacement(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    current: CommerceView | None,
    action: dict[str, Any],
    *,
    english: bool = False,
) -> CommerceView:
    """Replace one line in a saved, unadded bundle without mutating the cart."""
    from app.services.commerce.conversation import _same_shopping_needs

    old_sku, new_sku = action.get("old_sku_id"), action.get("new_sku_id")
    quantity, index = action.get("quantity"), action.get("bundle_index")
    if (
        not isinstance(old_sku, str)
        or not isinstance(new_sku, str)
        or old_sku == new_sku
        or type(quantity) is not int
        or not 1 <= quantity <= 50
        or type(index) is not int
        or not 0 <= index < 3
    ):
        raise ValidationError("请选择方案、原商品、替代商品和数量。")
    item = (
        await validate_displayed_items(conversation, owner, session_id, current, action, [new_sku])
    )[0]
    message_id, previous = await latest_shopping_snapshot(conversation, session_id)
    assert current is not None
    if previous is None or message_id != action.get("message_id") or index >= len(previous.bundles):
        raise ConflictError("方案已变化，请重新核算。")
    context = await conversation._shopping_context(owner, session_id)
    if (
        previous.bundles_stale
        or current.bundles_stale
        or not _same_shopping_needs(previous.bundles_context, context)
    ):
        raise ConflictError("选购需求已变化，请重新核算。")
    bundle = previous.bundles[index]
    quantities = {line.sku_id: line.quantity for line in bundle.lines}
    if old_sku not in quantities or quantity > quantities[old_sku]:
        raise ValidationError("方案中所选商品的数量不足。")
    quantities[old_sku] -= quantity
    if not quantities[old_sku]:
        del quantities[old_sku]
    quantities[new_sku] = quantities.get(new_sku, 0) + quantity
    shown = [
        p for block in previous.blocks if isinstance(block, CatalogBlock) for p in block.items
    ][:5]
    if not set(quantities).issubset({p.sku_id for p in shown}):
        raise ConflictError("方案商品已不在当前候选中，请重新核算。")
    live = [
        item
        if original.sku_id == new_sku
        else carry_requirement_conflicts(
            original, await conversation.purchases.port.get_product(owner, original.sku_id), context
        )
        for original in shown
    ]
    cart = next((block.cart for block in current.blocks if isinstance(block, CartBlock)), None)
    scope = bundle.cart_preview.scope if bundle.cart_preview else "unknown"
    # The visitor may replace an item with a different category. The original
    # title and missing-items assessment no longer describe the revised set.
    updated = build_bundle_options(
        live,
        [
            {
                "label": "Adjusted combination" if english else "调整后的方案",
                "lines": [{"sku_id": sku, "quantity": count} for sku, count in quantities.items()],
                "missing": [],
            }
        ],
        bundle.budget_minor,
        cart=cart,
        include_cart_preview=True,
        budget_scope=scope,
    )
    updated[0] = updated[0].model_copy(
        update={
            "previous_total_minor": bundle.total_minor,
            "replacement_delta_minor": updated[0].total_minor - bundle.total_minor,
        }
    )
    return current.model_copy(
        update={
            "blocks": [
                CatalogBlock(items=live, total_estimate=len(live)),
                *[block for block in current.blocks if not isinstance(block, CatalogBlock)],
            ],
            "bundles": updated,
            "bundles_context": context,
            "bundles_stale": False,
            "comparison": None,
        }
    )


async def preview_replacement(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    current: CommerceView | None,
    action: dict[str, Any],
) -> CommerceView:
    from app.services.commerce.conversation import _same_shopping_needs

    new_sku = action.get("new_sku_id")
    old_sku = action.get("old_sku_id")
    quantity = action.get("quantity")
    if (
        not isinstance(new_sku, str)
        or not isinstance(old_sku, str)
        or type(quantity) is not int
        or not 1 <= quantity <= 50
    ):
        raise ValidationError("请选择原商品、替代商品和数量。")
    if current is None or current.stage not in {"cart", "quoted"}:
        raise ConflictError("当前没有可修改的购物车。")
    new_item = (
        await validate_displayed_items(conversation, owner, session_id, current, action, [new_sku])
    )[0]
    cart = next((block.cart for block in current.blocks if isinstance(block, CartBlock)), None)
    if not cart or not any(line.sku_id == old_sku for line in cart.lines):
        raise ValidationError("购物车中没有所选原商品。")
    old_item = await conversation.purchases.port.get_product(owner, old_sku)
    changes = calculate_cart_changes(
        cart,
        [CartEdit("replace", old_sku, quantity, new_sku)],
        {old_sku: old_item, new_sku: new_item},
    )
    context = await conversation._shopping_context(owner, session_id)
    _, previous = await latest_shopping_snapshot(conversation, session_id)
    budget, captured_scope = shopping_budget(context)
    if (
        budget is None
        and previous
        and previous.bundles
        and not previous.bundles_stale
        and _same_shopping_needs(previous.bundles_context, context)
    ):
        budget = previous.bundles[0].budget_minor
    scope = captured_scope if budget is not None else "unknown"
    # Match the cart edit tool: new items cost their full price. The removed
    # line affects the cart total, but does not discount the new SKU.
    added_minor = new_item.unit_price_minor * quantity
    subject = added_minor if scope == "added" else changes.after_minor
    preview = CartPreview(
        before_minor=changes.before_minor,
        delta_minor=changes.delta_minor,
        after_minor=changes.after_minor,
        scope=scope,
        remaining_minor=budget - subject if budget is not None and scope != "unknown" else None,
        orderable=True,
        changes=[
            CartPreviewLine(
                sku_id=sku,
                before_qty=changes.before.get(sku, 0),
                after_qty=changes.after.get(sku, 0),
            )
            for sku in dict.fromkeys([*changes.before, *changes.after])
            if changes.before.get(sku, 0) != changes.after.get(sku, 0)
        ],
    )
    return current.model_copy(
        update={
            "replacement_preview": ReplacementPreview(
                old_sku_id=old_sku,
                new_sku_id=new_sku,
                old_name=old_item.name,
                new_name=new_item.name,
                quantity=quantity,
                budget_minor=budget,
                preview=preview,
            ),
            "blocks": [
                CatalogBlock(items=[new_item], total_estimate=1),
                *[block for block in current.blocks if not isinstance(block, CatalogBlock)],
            ],
            # This snapshot replaces a cart line. An add-only option would
            # quote a second, different total for the very same selection.
            "bundles": [],
            "bundles_stale": False,
            "comparison": None,
            "bundles_context": context,
        }
    )


async def reprice_replacement(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    view: CommerceView,
    context: dict[str, Any],
) -> CommerceView | None:
    """Keep the active cart operation when only its budget changed."""
    from app.services.commerce.conversation import _same_shopping_needs

    message_id, prior = await latest_shopping_snapshot(conversation, session_id)
    if (
        not prior
        or not prior.replacement_preview
        or not prior.bundles_context
        or prior.purchase_id != view.purchase_id
        or prior.version != view.version
        or prior.stage != view.stage
        or view.comparison
    ):
        return None
    old = prior.replacement_preview
    budget, scope = shopping_budget(context)
    if budget is None or (budget, scope) == (old.budget_minor, old.preview.scope):
        return None

    def without_budget(source: dict[str, Any]) -> dict[str, Any]:
        # Rephrasing a planner's inferred goal is not a visitor change.
        # Retain explicit goals, preferences, policy and all fit checks.
        fields = {
            k: v
            for k, v in source.get("fields", {}).items()
            if k not in {"budget", "budget_scope"}
            and not (k == "goal" and v.get("source") == "inferred")
        }
        return {**source, "fields": fields, "budget_minor": None}

    if not _same_shopping_needs(without_budget(prior.bundles_context), without_budget(context)):
        return None
    if view.bundles:
        # The planner can describe the replacement SKU or the resulting
        # basket. Neither authorizes adding that basket a second time.
        cart = next((b.cart for b in view.blocks if isinstance(b, CartBlock)), None)
        if not cart or any(option.missing for option in view.bundles):
            return None
        before = {line.sku_id: line.quantity for line in cart.lines}
        after = dict(before)
        for change in old.preview.changes:
            if change.before_qty != before.get(change.sku_id, 0):
                return None
            if change.after_qty:
                after[change.sku_id] = change.after_qty
            else:
                after.pop(change.sku_id, None)
        target = {old.new_sku_id: old.quantity}
        plans = [{line.sku_id: line.quantity for line in option.lines} for option in view.bundles]
        if not any(plan in (target, after) for plan in plans):
            return None
        if any(
            plan.get(old.new_sku_id) not in (old.quantity, after.get(old.new_sku_id))
            or any(
                sku != old.new_sku_id and qty not in (before.get(sku), after.get(sku))
                for sku, qty in plan.items()
            )
            for plan in plans
        ):
            return None
    else:
        # A detail lookup may return sibling variants. Keep the exact selected
        # SKU if still present, never substitute even a same-price sibling.
        items = [
            item for block in view.blocks if isinstance(block, CatalogBlock) for item in block.items
        ][:5]
        if items and (
            not any(item.sku_id == old.new_sku_id for item in items)
            or len({item.product_id for item in items}) > 1
        ):
            return None
    return await preview_replacement(
        conversation,
        owner,
        session_id,
        view,
        {
            "message_id": message_id,
            "purchase_id": prior.purchase_id,
            "version": prior.version,
            "old_sku_id": old.old_sku_id,
            "new_sku_id": old.new_sku_id,
            "quantity": old.quantity,
        },
    )


async def apply_replacement(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    current: CommerceView | None,
    action: dict[str, Any],
) -> CommerceView:
    from app.services.commerce.conversation import _same_shopping_needs

    message_id, previous = await latest_shopping_snapshot(conversation, session_id)
    if (
        current is None
        or previous is None
        or message_id != action.get("message_id")
        or current.purchase_id != action.get("purchase_id")
        or current.purchase_id != previous.purchase_id
        or current.version != action.get("version")
        or current.version != previous.version
        or current.stage not in {"cart", "quoted"}
        or previous.replacement_preview is None
    ):
        raise ConflictError("替换方案或购物车已变化，请重新核算。")
    context = await conversation._shopping_context(owner, session_id)
    budget, scope = shopping_budget(context)
    if not _same_shopping_needs(previous.bundles_context, context) or shopping_budget(
        previous.bundles_context
    ) != (budget, scope):
        raise ConflictError("选购需求已变化，请重新核算。")
    proposal = previous.replacement_preview
    # A saved combination can supply an amount absent from the task fields.
    # A legacy preview that dropped a known budget must be recalculated.
    if budget is None:
        budget = proposal.budget_minor
    if budget is not None and (proposal.budget_minor != budget or proposal.preview.scope != scope):
        raise ConflictError("替换预算已变化，请重新核算。")
    cart = next((block.cart for block in current.blocks if isinstance(block, CartBlock)), None)
    old_item = await conversation.purchases.port.get_product(owner, proposal.old_sku_id)
    new_item = await conversation.purchases.port.get_product(owner, proposal.new_sku_id)
    shown_item = next(
        (
            item
            for block in previous.blocks
            if isinstance(block, CatalogBlock)
            for item in block.items
            if item.sku_id == proposal.new_sku_id
        ),
        None,
    )
    if shown_item is None or shown_item.unit_price_minor != new_item.unit_price_minor:
        raise ConflictError("替换商品价格无法核实，请重新核算。")
    if any(new_item.attributes.get(key) != value for key, value in shown_item.attributes.items()):
        raise ConflictError("替换商品规格已变化，请重新核算。")
    changes = calculate_cart_changes(
        cart,
        [CartEdit("replace", proposal.old_sku_id, proposal.quantity, proposal.new_sku_id)],
        {proposal.old_sku_id: old_item, proposal.new_sku_id: new_item},
    )
    from app.services.commerce.policy_applicability import require_supported_additions

    await require_supported_additions(
        conversation, owner, session_id, current.purchase_id, current.version, [proposal.new_sku_id]
    )
    if (changes.before_minor, changes.delta_minor, changes.after_minor) != (
        proposal.preview.before_minor,
        proposal.preview.delta_minor,
        proposal.preview.after_minor,
    ):
        raise ConflictError("商品价格或购物车已变化，请重新核算。")
    if budget is not None:
        require_budget_amounts(
            budget, scope, new_item.unit_price_minor * proposal.quantity, changes.after_minor
        )
    return await conversation.purchases.update_cart_lines(
        owner, current.purchase_id, changes.lines, current.version
    )
