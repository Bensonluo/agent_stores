"""A recommendation can select references but can never author a price or value."""

from datetime import UTC, datetime

import pytest

from app.models.schemas.commerce import CatalogBlock, CommerceView, NeedCheck
from app.services.commerce.bundles import checked_advice
from app.services.commerce.comparison import compare_selection
from app.tests.unit.services.commerce.test_bundle_preview import item


def _page() -> CommerceView:
    a, b, c = item("opt-a", 10100), item("opt-b", 14000), item("opt-c", 14000)
    a.attributes = {"材质": "木", "位置": "侧"}
    b.attributes = {"材质": "钢"}
    c.attributes = {"材质": "铝"}
    b.name = c.name = "同一型号"
    return CommerceView(
        purchase_id="p",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[a, b, c])],
    )


def test_legacy_advice_cannot_swap_prices_or_variant_details() -> None:
    page = _page()
    for projected in (False, True):
        text = checked_advice(
            "opt-a ¥140 铝\nopt-c ¥101 木", page, english=False, bind_catalog=projected
        )
        lines = text.splitlines()
        assert "opt-a" in lines[0] and "¥101" in lines[0] and "木" in lines[0]
        assert "opt-b" in lines[1] and "¥140" in lines[1] and "钢" in lines[1]
        assert "opt-c" in lines[2] and "铝" in lines[2] and "钢" not in lines[2]


@pytest.mark.parametrize(
    "body",
    [
        '{"recommendations":[{"sku_id":"other"}]}',
        '{"recommendations":[{"sku_id":"opt-c","price":3}]}',
        '{"recommendations":[{"sku_id":"opt-b"},{"sku_id":"opt-b"}]}',
        '{"recommendations": [{',
    ],
)
def test_no_raw_or_invented_selector_payload(body: str) -> None:
    assert checked_advice(body, _page(), english=True) == ""


def test_selector_is_bounded_by_stock_budget_and_comparison() -> None:
    page = _page()
    block = page.blocks[0]
    assert isinstance(block, CatalogBlock)
    body = (
        '{"recommendations":[{"sku_id":"opt-a"},{"sku_id":"opt-c","attributes":["材质","虚构"]}]}'
    )
    assert "opt-c" not in checked_advice(body, page, english=False, budget_minor=12000)
    page.comparison = compare_selection(block.items[1:], None)
    text = checked_advice(body, page, english=False)
    assert "铝" in text and "木" not in text and "虚构" not in text
    block.items[2].available_quantity = 0
    assert checked_advice(body, page, english=False) == ""


def test_comparison_reuses_axes_but_not_stale_facts() -> None:
    block = _page().blocks[0]
    assert isinstance(block, CatalogBlock)
    first, second = block.items[:2]
    first.need_checks = [
        NeedCheck(
            category_id="group",
            kind="preference",
            attribute="位置",
            status="unknown",
            basis="semantic",
            evidence="方便携带",
        )
    ]
    prior = compare_selection([first, second], None)
    assert prior.items[0].attributes[0].name == "位置"
    assert "位置" in prior.items[1].unknown
    first.attributes["位置"] = "上"
    first.unit_price_minor = 14000
    refreshed = compare_selection([second, first], prior)
    assert refreshed.items[1].unit_price_minor == 14000
    assert refreshed.items[1].attributes[0].value == "上"
