"""Comparison facts must come from the current provider-backed candidates."""

from typing import Any

from app.models.schemas.commerce import CatalogItem
from app.services.commerce.comparison import (
    compare_selection,
    differing_specs,
    register_comparison_tool,
)
from app.services.commerce.conversation import describe_comparison
from app.services.dialogue.tools import ToolRegistry


def item(sku: str, price: int, attributes: dict[str, str]) -> CatalogItem:
    return CatalogItem(
        product_id=sku,
        sku_id=sku,
        name=sku,
        description="demo",
        attributes=attributes,
        unit_price_minor=price,
        available_quantity=3,
        max_order_quantity=2,
    )


def test_difference_summary_distinguishes_unknowns_from_proven_differences():
    first = item("A", 10000, {"品牌": "A", "规格": "M", "材质": "棉", "颜色": "蓝"})
    second = item("B", 10000, {"品牌": "B", "规格": "L", "材质": "棉"})
    third = item("C", 12990, {"品牌": "C", "规格": "L", "材质": "棉", "颜色": "绿"})
    pair = compare_selection([first, second], None)
    assert "单价相同。规格不同。" in describe_comparison(pair)
    assert "Same unit price." in describe_comparison(pair, english=True)
    trio = compare_selection([second, third, first], None)
    assert differing_specs(trio) == ["规格"]
    assert "相差 ¥29.90。规格不同。" in describe_comparison(trio)
    assert "颜色: 未提供" in describe_comparison(trio)
    assert "¥29.90" in describe_comparison(trio, english=True)


async def test_comparison_uses_provider_values_and_marks_missing_attributes():
    candidates = [item("A", 10000, {"连接": "蓝牙"}), item("B", 20000, {"续航": "20小时"})]
    displayed: list[dict[str, Any]] = []
    registry = ToolRegistry()
    register_comparison_tool(registry, lambda: candidates, displayed.append)
    result = await registry.execute(
        "commerce:compare_products",
        {"sku_ids": ["B", "A"], "attribute_keys": ["连接", "续航"]},
    )
    assert result.success
    first, second = displayed[0]["items"]
    assert (first["sku_id"], first["unit_price_minor"]) == ("B", 20000)
    assert first["attributes"] == [{"name": "续航", "value": "20小时"}]
    assert first["unknown"] == ["连接"]
    assert second["attributes"] == [{"name": "连接", "value": "蓝牙"}]
    assert second["unknown"] == ["续航"]


async def test_comparison_rejects_stale_and_duplicate_skus_without_publishing():
    candidates = [item("A", 10000, {}), item("B", 20000, {})]
    displayed: list[dict[str, Any]] = []
    registry = ToolRegistry()
    register_comparison_tool(registry, lambda: candidates, displayed.append)
    for sku_ids in (["A", "C"], ["A", "A"]):
        result = await registry.execute(
            "commerce:compare_products", {"sku_ids": sku_ids, "attribute_keys": ["连接"]}
        )
        assert not result.success
    assert displayed == []


async def test_comparison_does_not_mark_catalog_price_and_stock_missing():
    displayed: list[dict[str, Any]] = []
    registry = ToolRegistry()
    register_comparison_tool(
        registry, lambda: [item("A", 10000, {}), item("B", 20000, {})], displayed.append
    )
    result = await registry.execute(
        "commerce:compare_products",
        {"sku_ids": ["A", "B"], "attribute_keys": ["价格", "库存", "限购", "续航"]},
    )
    assert result.success
    assert all(entry["unknown"] == ["续航"] for entry in displayed[0]["items"])


def test_comparison_preserves_seller_and_actual_stock_even_when_not_spec_keys():
    first = item("A", 46900, {"商户": "shop-a", "颜色": "白色"})
    second = item("B", 49900, {"商户": "shop-b", "颜色": "白色"})
    second.available_quantity = 0
    pair = compare_selection([first, second], None)
    for english, stock, empty in [
        (False, "可售 3 件", "可售 0 件"),
        (True, "In stock: 3", "In stock: 0"),
    ]:
        reply = describe_comparison(pair, english=english)
        assert "shop-a" in reply and "shop-b" in reply
        assert stock in reply and empty in reply
