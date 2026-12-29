"""Request-local supply for catalog discovery. Never changes an existing order's owner."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from app.models.schemas.commerce import CartLine, CatalogFilters, CatalogItem, SupplyScope
from app.services.dialogue.tools import ToolRegistry

_scope: ContextVar[SupplyScope] = ContextVar("shopping_supply", default="mixed")


def current_scope() -> SupplyScope:
    return _scope.get()


@contextmanager
def supply_scope(scope: SupplyScope) -> Iterator[None]:
    # A conversation and its provider may be shared by concurrent guest requests.
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


def scoped_filters(filters: CatalogFilters | None) -> CatalogFilters | None:
    scope = current_scope()
    if scope == "mixed":
        return filters
    return (filters or CatalogFilters()).model_copy(update={"supply_scope": scope})


def eligible(item: CatalogItem | CartLine) -> bool:
    shop = item.attributes.get("商户")
    match current_scope():
        case "merchant":
            return bool(shop and shop != "demo-store")
        case "virtual":
            return not shop and not item.sku_id.startswith("SKU-M")
        case _:
            return True


def scoped_tools(registry: ToolRegistry) -> ToolRegistry:
    if current_scope() != "merchant":
        return registry
    # No speculative catalog creation when the buyer wants stocked merchant goods.
    result = ToolRegistry(action_ledger=registry.action_ledger)
    for tool in registry.exportable_tools():
        if tool.name != "commerce_propose_category":
            result.register(tool)
    return result
