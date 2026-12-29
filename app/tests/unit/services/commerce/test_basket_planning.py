"""Provider decisions, evidence, and guest-facing multi-item previews."""

from unittest.mock import AsyncMock

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.config.settings import settings
from app.models.schemas.commerce import CatalogItem, CatalogPage
from app.services.commerce.basket_planning import BasketSearch, read_request
from app.tests.e2e import basket_eval, basket_transfer
from app.tests.e2e.shopping_eval import store
from app.tests.evaluation.test_guest_commerce_flow import _chat, _turn_payload


@pytest.fixture(scope="module")
def categories():
    return VirtualCatalog().taxonomy().categories


PAIR = "一把机械键盘和一只鼠标，总预算300元"


@pytest.mark.parametrize(
    "tail",
    [
        "直接帮我下单",
        "现在加购",
        "还有一副耳机",
        "再加一台神秘乐器",
        "一只未知颜色的鼠标",
        "顺便告诉我退货政策",
        "同店，必须来自不同的商户",
        "尽量同店",
        "两件必须同店，三件来自不同商户",
        "鼠标最多60元，鼠标最多70元",
        "优先静音",
        "鼠标指定没人听过的牌子",
        "分开付款",
        "总预算400元",
    ],
)
def test_unresolved_evidence_keeps_the_full_planner(categories, tail):
    assert read_request(PAIR + "，" + tail, categories) is None


def test_bind_shelf_qualifiers(categories):
    request = read_request(
        "机械键盘、鼠标各一个，总预算300元，鼠标只要白色的，鼠标最多39.50元。", categories
    )
    assert request and request.lines[0].limit is None
    mouse = request.lines[1]
    assert not mouse.shop and mouse.limit == 3950 and mouse.need.attributes == {"颜色": "白色"}
    assert read_request("一只黑色鼠标和一把机械键盘，总预算300元，鼠标指定白色", categories) is None
    assert read_request("一根1米USB-X数据线和一台音箱，总预算500元", categories) is None


def test_scoped_approval_never_accepts_a_partial_list_or_a_write(categories):
    gate = BasketSearch(read_request(PAIR + "，必须同店", categories))
    assert gate.request
    args = gate.request.arguments()
    tool = {"name": "commerce_search_products", "arguments": args}
    assert gate.approve([tool]) and gate.accepts(
        {**args, "user_id": 85, "session_id": 7, "language": "zh"}
    )
    assert not gate.accepts({**args, "store_id": "other"})
    for calls in (
        [],
        [tool, tool],
        [{**tool, "name": "commerce_set_cart"}],
        [{**tool, "arguments": {**args, "sellers": "any"}}],
        [{**tool, "arguments": {**args, "line_ids": ["L1", "L1"]}}],
        [{**tool, "arguments": "invalid"}],
    ):
        assert not gate.approve(calls)
        assert not gate.accepts(args)


@pytest.mark.parametrize("stream", [True, False])
async def test_gap_survives_guest_projection(tmp_path, stream):
    async with store(False, tmp_path, basket_eval.OFFERS) as shop:
        shop.llm.plans = [
            {"tool": "search_products", "arguments": {"line_ids": ["L1", "L2"], "sellers": "same"}}
        ]
        response = await _chat(
            shop.client, shop.browser, basket_eval.CASES["same_impossible"].text, stream=stream
        )
        payload, text = _turn_payload(response, stream=stream)
        assert "¥14.00" in text and not payload["ui"].get("bundles")
        assert await shop.core.database.read(basket_eval.clean)


async def test_single_shelf_price_limit_does_not_hide_adjacent_items(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "COMMERCE_COMPACT_LOOKUP", False)
    async with store(False, tmp_path, basket_eval.OFFERS) as shop:
        shop.llm.plans = [
            {"tool": "search_products", "arguments": {"query": "机械键盘", "sort": "price_asc"}},
            None,
        ]
        response = await _chat(shop.client, shop.browser, PAIR + "，鼠标最多60元，必须同店。")
        payload = response.json()["ui"]
        visible = {
            i["sku_id"] for b in payload["blocks"] if b["type"] == "catalog" for i in b["items"]
        }
        assert payload["bundles"]
        for option in payload["bundles"]:
            assert {line["sku_id"] for line in option["lines"]} <= visible
            assert len({line["attributes"]["商户"] for line in option["lines"]}) == 1
            assert all(
                line["unit_price_minor"] <= 6000
                for line in option["lines"]
                if "鼠标" in line["name"]
            )


async def test_same_seller_recovery_search_is_bounded(tmp_path, monkeypatch):
    async with store(False, tmp_path, basket_eval.OFFERS) as shop:

        def item(sku, seller, category, price):
            return CatalogItem(
                product_id="p" + sku,
                sku_id=sku,
                name=sku,
                description="",
                attributes={"商户": seller},
                category_id=category,
                unit_price_minor=price,
                available_quantity=1,
                max_order_quantity=1,
            )

        async def search(owner, query, *, filters, sort, page_size):
            assert sort == "price_asc" and owner == 1
            if query == "鼠标":
                return CatalogPage(items=[item("mouse", "shop-b", "mouse", 3900)], total_estimate=1)
            if filters.store_id:
                assert filters.store_id == "shop-b" and page_size <= 5
                return CatalogPage(
                    items=[item("keyboard", "shop-b", "keyboard", 12500)], total_estimate=1
                )
            return CatalogPage(
                items=[item(f"k{i}", "shop-a", "keyboard", 10000 + i) for i in range(20)],
                next_page_token="next",
                total_estimate=21,
            )

        replacement = AsyncMock(side_effect=search)
        monkeypatch.setattr(shop.purchases.port, "search_products", replacement)
        shop.llm.plans = [
            {"tool": "search_products", "arguments": {"line_ids": ["L1", "L2"], "sellers": "same"}}
        ]
        response = await _chat(shop.client, shop.browser, PAIR + "，必须同一家店。")
        options = response.json()["ui"]["bundles"]
        assert options[0]["total_minor"] == 16400
        assert replacement.await_count == 3
        assert await shop.core.database.read(basket_eval.clean)


@pytest.mark.parametrize("name", list(basket_eval.CASES))
async def test_merchant_cases(tmp_path, name):
    result = await basket_eval.trial(name, basket_eval.CASES[name], tmp_path, False)
    assert result["passed"], result["checks"]
    if name == "three_sellers":
        assert all(s in result["content"] for s in basket_eval.SELLERS.values())


@pytest.mark.parametrize("name", list(basket_transfer.CASES))
async def test_generated_and_mixed_cases(tmp_path, name):
    result = await basket_transfer.trial(name, basket_transfer.CASES[name], tmp_path, False)
    assert result["passed"], result["checks"]
