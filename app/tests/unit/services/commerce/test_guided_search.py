"""Read-only guide checks on the same catalog and registry as checkout."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.models.schemas.commerce import CatalogBlock, CatalogFilters, CatalogTaxonomy
from app.services.commerce.catalog_constraints import explicit_price_cap
from app.services.commerce.guidance import TurnCatalog, explain_empty, guided_context, ranking_hints
from app.services.commerce.shopping_needs import assess_candidates


@pytest.fixture
def catalog():
    return VirtualCatalog()


def monitor(catalog):
    return [
        c.catalog_entry()
        for c in catalog.registry_taxonomy().categories
        if c.category_id == "monitor"
    ]


def test_stable_intent_window_across_unhinted_followup(catalog):
    categories = monitor(catalog)
    hints = ranking_hints("写代码打游戏", {}, categories, None)
    assert {h.attribute for h in hints} == {"刷新率", "分辨率"}

    def search(size, boosts, token=None, sort="relevance"):
        return catalog.search(
            query="显示器",
            filters=CatalogFilters(boosts=boosts),
            sort=sort,
            page_size=size,
            page_token=token,
            stock_deltas={},
        )

    vanilla = search(40, [])
    full = search(40, hints)
    assert {i.sku_id for i in vanilla.items[:16]} <= {i.sku_id for i in full.items}
    assert len({i.sku_id for i in full.items}) == 40
    assert search(5, hints, sort="price_asc") == search(5, [], sort="price_asc")
    combined = []
    token = None
    for _ in range(8):
        page = search(5, [] if token else hints, token)
        combined.extend(page.items)
        token = page.next_page_token
    assert combined == full.items
    context = guided_context("写代码打游戏", {}, hints)
    checked = assess_candidates(full.items, context, categories)
    assert len(checked[0].need_checks) == 2
    assert all(c.actual == checked[0].attributes[c.attribute] for c in checked[0].need_checks)


def test_preferences_are_soft_and_scoped(catalog):
    categories = monitor(catalog)
    saved = {"monitor.color": "白色", "keyboard.size": "87键", "limit": "400"}
    hints = ranking_hints("选个显示器", {}, categories, None, saved)
    assert len(hints) == 1 and hints[0].source == "saved"
    assert not ranking_hints("忘掉偏好，选个显示器", {}, categories, None, saved)
    assert not ranking_hints("这次要黑色显示器", {}, categories, None, saved)
    assert not ranking_hints("不打游戏", {}, categories, None)
    assert not ranking_hints(
        "选个显示器", {}, categories, CatalogFilters(attributes={"颜色": ["黑色"]}), saved
    )
    page = catalog.search(
        query="显示器",
        filters=CatalogFilters(boosts=hints),
        sort="relevance",
        page_size=32,
        page_token=None,
        stock_deltas={},
    )
    assert page.items[0].attributes["颜色"] == "白色"
    assert any(i.attributes["颜色"] != "白色" for i in page.items)


@pytest.mark.parametrize(
    "message,cap",
    [
        ("预算630元。只列有现货的，不要下单。", 63000),
        ("预算630元左右", None),
        ("之前的预算630元", None),
        ("预算630元，预算800元", None),
    ],
)
def test_scoped_amount(message, cap):
    assert explicit_price_cap(message) == cap


async def test_brief_and_search_share_successful_reads_only(catalog):
    data = CatalogTaxonomy(categories=monitor(catalog))
    service = SimpleNamespace(discover_catalog=AsyncMock(side_effect=[TimeoutError(), data, data]))
    turn = TurnCatalog(service, 42)
    assert await turn.brief("推荐显示器") is None
    assert (await turn.brief("推荐显示器"))["category_id"] == "monitor"
    assert await turn.read({"monitor"}) == data
    assert service.discover_catalog.await_count == 2
    assert await TurnCatalog(service, 43).read() == data
    assert service.discover_catalog.await_count == 3


async def test_budget_recovery_never_substitutes_or_retries_a_write(catalog):
    def page(items):
        return SimpleNamespace(
            blocks=[CatalogBlock(items=items)], stage="shopping", purchase_id="cart"
        )

    candidate = catalog.materialize(0, 0)
    service = SimpleNamespace(search=AsyncMock(return_value=page([candidate])))
    f = CatalogFilters(
        max_price_minor=1,
        store_id="demo-store",
        attributes={"尺寸": [candidate.attributes["尺寸"]]},
    )
    original = page([])
    assert await explain_empty(service, 1, original, "显示器", f) == "budget"
    assert service.search.await_count == 1
    assert service.search.await_args.kwargs["filters"] == f.model_copy(
        update={"max_price_minor": None}
    )
    assert original.blocks[0].items == [] and f.max_price_minor == 1
    assert await explain_empty(service, 1, page([candidate]), "显示器", f) is None
    assert service.search.await_count == 1


def test_three_lanes_reach_beyond_first_32(catalog):
    from app.commerce_provider.ranking import shortlist_order

    items = [
        catalog.materialize(0, 0).model_copy(
            update={
                "sku_id": str(i),
                "available_quantity": 2,
                "attributes": {
                    "刷新率": "144Hz" if i == 71 else "60Hz",
                    "颜色": "白色" if i == 90 else "黑色",
                },
            }
        )
        for i in range(96)
    ]
    hints = ranking_hints("打游戏用的显示器", {}, monitor(catalog), None, {"monitor.color": "白色"})
    order = shortlist_order(items, CatalogFilters(boosts=hints), "显示器")
    assert order[:2] == [71, 90] and sorted(order) == list(range(96))


async def test_confirmed_preference_hydration_and_forget():
    from app.tests.unit.services.commerce.test_watch_preference_wiring import (
        VISITOR,
        RecordingPlanner,
        make_conversation,
    )

    conv, _, prefs, engine = await make_conversation(RecordingPlanner([]))
    try:
        await prefs.save(VISITOR, "monitor.color", "白色", source="confirmed")
        await prefs.save(VISITOR, "monitor.size", "24英寸", source="inferred")
        ranking = {}
        await conv._preference_note(VISITOR, ranking)
        assert ranking == {"monitor.color": "白色"}
        await prefs.forget(VISITOR, "monitor.color")
        new = {}
        await conv._preference_note(VISITOR, new)
        assert new == {}
    finally:
        await engine.dispose()
