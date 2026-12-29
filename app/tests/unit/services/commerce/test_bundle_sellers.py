"""Seller facts survive the provider → preview → assistant path."""

import json
from datetime import UTC, datetime

import pytest

from app.commerce_provider.inventory import merchant_item
from app.models.schemas.commerce import CatalogBlock, CatalogItem, CommerceView
from app.services.commerce.bundles import build_bundle_options, checked_advice
from app.tests.unit.services.commerce.test_bundle_preview import item


def _listing(sku: str, store: str, name: str = "") -> CatalogItem:
    return merchant_item(
        {
            "sku_id": sku,
            "store_id": store,
            "category_id": "keyboard",
            "name": "K3",
            "attributes": json.dumps({"店铺": name, "商户": "forged"}),
            "price": 12900,
            "initial": 5,
            "cap": 3,
        },
        0,
    )


def _preview(items: list[CatalogItem], english: bool = False) -> tuple[CommerceView, str]:
    proposal = {
        "label": "invented",
        "lines": [
            {"sku_id": row.sku_id, "quantity": 1, "attributes": {"店铺": "invented"}}
            for row in items
        ],
    }
    view = CommerceView(
        purchase_id="preview",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=items)],
        bundles=build_bundle_options(items, [proposal], budget_minor=30000, label_english=english),
    )
    return view, checked_advice("invented", view, english=english, built_bundles=True)


@pytest.mark.parametrize("english", [True, False])
def test_bundle_shows_each_actual_seller_and_keeps_generated_goods(english: bool) -> None:
    generated = item("SKU-12345678", 3000)
    view, text = _preview(
        [
            _listing("SKU-MA", "shop-a", "青禾数码"),
            _listing("SKU-MB", "shop-b", "星桥办公"),
            generated,
        ],
        english,
    )
    lines = view.bundles[0].lines
    assert [line.attributes.get("商户") for line in lines] == ["shop-a", "shop-b", None]
    assert "K3 × 1 (青禾数码 · shop-a · ¥129)" in text
    assert "K3 × 1 (星桥办公 · shop-b · ¥129)" in text
    assert "demo-store · ¥30" in text
    assert "forged" not in text and "invented" not in text
    assert "¥288" in text and "¥12" in text
    assert "demo-store" not in _preview([generated], english)[1]


def test_opaque_store_keys_do_not_become_variant_names_or_labels() -> None:
    hidden = "abc1234567890abcde"
    opaque = "a0b6c42c-0cee-463b-81c9-85d9638044bd"
    view, text = _preview(
        [
            _listing("SKU-MA", hidden),
            _listing("SKU-MB", opaque, "星桥办公"),
            _listing("SKU-MC", "shop-c"),
        ]
    )
    assert "星桥办公" in text and "shop-c" in text
    for key in [hidden, opaque]:
        assert key not in text and key not in view.bundles[0].label
