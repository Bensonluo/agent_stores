"""In-stock alternatives block (S3): the all-out-of-stock rule.

A search turn whose first page is entirely out of stock earns one
server-rendered alternatives block — same query, in stock only, at most
three items, SKUs already shown excluded. Pinned here as a pure function
over provider rows: any other outcome (empty primary, a mix, no
in-stock matches) yields None — no card rather than an empty one.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from app.models.schemas.commerce import CatalogBlock, CatalogItem
from app.services.commerce.tools import in_stock_alternatives_block


def _item(sku: str, quantity: int) -> CatalogItem:
    return CatalogItem(
        product_id="p1",
        sku_id=sku,
        name=f"商品 {sku}",
        description="模拟商品",
        attributes={"颜色": "黑"},
        unit_price_minor=9900,
        available_quantity=quantity,
        max_order_quantity=3,
    )


def _page(items: list[CatalogItem]) -> Any:
    """A page-like object: CatalogPage has .blocks with catalog blocks."""
    return SimpleNamespace(blocks=[CatalogBlock(items=items, total_estimate=len(items))])


class TestAlternativesRule:
    def test_all_out_of_stock_yields_an_alternatives_block(self) -> None:
        primary = [_item("A-01", 0), _item("A-02", 0)]
        alt_page = _page([_item("A-03", 5), _item("A-04", 2)])
        block = in_stock_alternatives_block(primary, alt_page)
        assert block is not None
        assert block.title == "有货的同类替代"
        assert [item.sku_id for item in block.items] == ["A-03", "A-04"]
        assert block.total_estimate == 2

    def test_primary_with_any_in_stock_item_yields_none(self) -> None:
        primary = [_item("A-01", 0), _item("A-02", 3)]
        assert in_stock_alternatives_block(primary, _page([_item("A-03", 5)])) is None

    def test_empty_primary_yields_none(self) -> None:
        assert in_stock_alternatives_block([], _page([_item("A-01", 5)])) is None

    def test_no_in_stock_alternatives_yields_none(self) -> None:
        primary = [_item("A-01", 0)]
        alt_page = _page([_item("A-02", 0), _item("A-03", 0)])
        assert in_stock_alternatives_block(primary, alt_page) is None

    def test_shown_skus_are_excluded_from_alternatives(self) -> None:
        """An in-stock alternative that was already on the primary page is
        not re-offered (it was the out-of-stock check's own twin)."""
        primary = [_item("A-01", 0)]
        alt_page = _page([_item("A-01", 5), _item("B-01", 5)])
        block = in_stock_alternatives_block(primary, alt_page)
        assert block is not None
        assert [item.sku_id for item in block.items] == ["B-01"]

    def test_alternatives_are_capped_at_three(self) -> None:
        primary = [_item("A-01", 0)]
        alt_page = _page([_item(f"B-{i:02d}", 5) for i in range(5)])
        block = in_stock_alternatives_block(primary, alt_page)
        assert block is not None and len(block.items) == 3

    def test_non_catalog_blocks_in_the_page_are_ignored(self) -> None:
        """A page that also carries a non-catalog block (cart/quote) has
        only its catalog blocks considered for alternatives."""
        oos = _item("A-01", 0)
        good = _item("B-01", 5)
        catalog = CatalogBlock(items=[good], total_estimate=1)
        page = SimpleNamespace(
            blocks=[SimpleNamespace(items=[oos]), catalog]  # one non-catalog block
        )
        block = in_stock_alternatives_block([oos], page)
        assert block is not None
        assert [item.sku_id for item in block.items] == ["B-01"]
