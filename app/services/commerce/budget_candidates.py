"""Keep recommendation candidates consistent with an explicit total budget."""

from typing import Any

from app.models.schemas.commerce import CatalogBlock, CommerceView
from app.services.commerce.bundles import shopping_budget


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
    budget, _ = shopping_budget(context)
    if budget is None:
        return view, False
    compared = {item.sku_id for item in view.comparison.items} if view.comparison else set()
    text = message.casefold()
    removed = False
    blocks = []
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
