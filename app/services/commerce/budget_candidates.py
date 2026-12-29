"""Keep recommendation candidates consistent with an explicit total budget."""

from typing import Any

from app.models.schemas.commerce import CatalogBlock, CommerceBlock, CommerceView
from app.services.commerce.bundles import shopping_budget
from app.services.commerce.catalog_constraints import bundle_ceiling, explicit_price_cap


def recommendation_budget(context: Any, message: str) -> int | None:
    """The projection can recover a literal price ceiling missed by the planner."""
    cap = explicit_price_cap(message)
    if "预算" in message:
        # A scoped budget can supersede a prior item limit without an
        # "under" suffix. A past cart total by itself is not such a limit.
        combined = bundle_ceiling(message)
        # A price bound on one shelf cannot be applied to its neighbours.
        # Keep ordinary per-item limits when there is no combined budget.
        if combined and "预算" in combined.evidence:
            cap = combined.minor
    return cap if cap is not None else shopping_budget(context)[0]


def project_budget_candidates(
    view: CommerceView,
    context: Any,
    message: str,
) -> tuple[CommerceView, bool]:
    """Hide unaffordable suggestions while retaining requested comparisons.

    A single item priced above the entire budget cannot fit either a new-item
    or an entire-cart budget. This is only a necessary condition; cheaper
    items still need the normal quantity and cart-total checks.
    """
    budget = recommendation_budget(context, message)
    if budget is None:
        return view, False
    compared = {item.sku_id for item in view.comparison.items} if view.comparison else set()
    text = message.casefold()
    removed = False
    blocks: list[CommerceBlock] = []
    for block in view.blocks:
        if not isinstance(block, CatalogBlock):
            blocks.append(block)
            continue
        items = []
        for item in block.items:
            # Exact names and IDs supplied by the visitor are explicit requests
            # to inspect that product, rather than unsolicited alternatives.
            named = any(
                len(value) >= 4 and value.casefold() in text
                for value in (item.sku_id, item.product_id, item.name)
            )
            if item.unit_price_minor > budget and item.sku_id not in compared and not named:
                removed = True
            else:
                items.append(item)
        blocks.append(block.model_copy(update={"items": items}))
    return (view.model_copy(update={"blocks": blocks}), removed)
