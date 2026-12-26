from datetime import UTC, datetime

import pytest

from app.models.schemas.commerce import CatalogBlock, CatalogItem, CommerceView, ProductComparison
from app.services.commerce.budget_candidates import project_budget_candidates


def product(sku: str, price: int) -> CatalogItem:
    return CatalogItem(
        product_id=sku,
        sku_id=sku,
        name=f"Product {sku}",
        description="",
        attributes={},
        unit_price_minor=price,
        available_quantity=1,
        max_order_quantity=1,
    )


def context(scope: str, *, source: str = "explicit") -> dict[str, object]:
    return {
        "budget_minor": 10000,
        "fields": {
            "budget": {"value": "100", "source": source, "evidence": "100"},
            "budget_scope": {"value": scope, "source": "explicit", "evidence": scope},
        },
    }


def view() -> CommerceView:
    return CommerceView(
        purchase_id="p",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[
            CatalogBlock(items=[product("SKU-A", 10000), product("SKU-B", 10001)], total_estimate=2)
        ],
    )


@pytest.mark.parametrize("scope", ["added", "cart", "unknown"])
def test_single_item_above_total_cannot_fit_any_scope(scope):
    result, removed = project_budget_candidates(view(), context(scope), "推荐商品")
    assert removed
    assert isinstance(result.blocks[0], CatalogBlock)
    assert [p.sku_id for p in result.blocks[0].items] == ["SKU-A"]


def test_inferred_or_missing_budget_is_not_a_hard_price_filter():
    assert not project_budget_candidates(view(), context("added", source="inferred"), "推荐商品")[1]
    assert not project_budget_candidates(view(), {}, "推荐商品")[1]


def test_explicitly_named_product_and_comparison_remain_visible():
    named, removed = project_budget_candidates(view(), context("cart"), "请查看 SKU-B")
    assert not removed
    assert isinstance(named.blocks[0], CatalogBlock)
    assert len(named.blocks[0].items) == 2
    comparison = ProductComparison.model_validate(
        {
            "items": [
                {
                    "sku_id": "SKU-A",
                    "name": "A",
                    "unit_price_minor": 10000,
                    "currency": "CNY",
                    "attributes": [],
                    "unknown": [],
                },
                {
                    "sku_id": "SKU-B",
                    "name": "B",
                    "unit_price_minor": 10001,
                    "currency": "CNY",
                    "attributes": [],
                    "unknown": [],
                },
            ]
        }
    )
    compared, removed = project_budget_candidates(
        view().model_copy(update={"comparison": comparison}), context("added"), "比较它们"
    )
    assert not removed
    assert isinstance(compared.blocks[0], CatalogBlock)
    assert len(compared.blocks[0].items) == 2
