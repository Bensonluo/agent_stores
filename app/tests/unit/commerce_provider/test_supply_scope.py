"""Catalog source filtering precedes ranking and pagination in every search."""

import pytest

from app.commerce_provider.errors import ProviderRejectedError
from app.commerce_provider.merchant_commands import execute
from app.models.schemas.commerce import CatalogFilters
from app.models.schemas.merchant import Draft, Publish
from app.tests.unit.commerce_provider.conftest import AUTH_HEADERS


async def listing(core, store, name, price, *, stock=3, listed=True):
    body = Draft(
        category="monitor",
        name=name,
        attributes={"颜色": "黑色", "品牌": "晴空"},
        price=price,
        initial=stock,
        cap=2,
    )
    draft = await execute(core, store, name, None, body, store, store)
    sku = draft["sku"]
    if listed:
        publish = Publish(listed=True, revision=draft["revision"])
        await execute(core, store, sku, sku, publish, store, store)
    return sku


@pytest.mark.parametrize("sort", ["relevance", "price_asc", "price_desc", "newest"])
async def test_independent_supply_and_virtual_pagination(core, sort):
    async def search(scope, token=None):
        return await core.search_products(
            1,
            "显示器",
            filters=CatalogFilters(supply_scope=scope),
            page_size=1,
            page_token=token,
            sort=sort,
        )

    virtual = await search("virtual")
    assert virtual.next_page_token
    await listing(core, "demo-store", "样品", 100)
    a = await listing(core, "shop-a", "晴空轻薄版", 120000)
    b = await listing(core, "shop-b", "晴空标准版", 110000)
    await listing(core, "shop-b", "尚未发布", 500, listed=False)
    await listing(core, "shop-b", "暂无库存", 600, stock=0)
    first = await search("merchant")
    assert first.total_estimate == 2 and first.next_page_token
    second = await search("merchant", first.next_page_token)
    assert second.total_estimate == 2 and second.next_page_token is None
    assert {first.items[0].sku_id, second.items[0].sku_id} == {a, b}
    assert (await search("virtual")) == virtual
    for scope in ("mixed", "virtual"):
        with pytest.raises(ProviderRejectedError):
            await search(scope, first.next_page_token)
    # The demo's own listing remains in the default mixed search.
    assert (await search("mixed")).total_estimate == virtual.total_estimate + 3


async def test_merchant_filters_intersect_and_never_fill_empty_stock_with_generated_items(core):
    a = await listing(core, "shop-a", "轻薄版", 130000)
    await listing(core, "shop-b", "标准版", 5000, stock=0)
    await listing(core, "demo-store", "展台版", 1500)

    async def search(query, scope="merchant", **kwargs):
        filters = CatalogFilters(supply_scope=scope, **kwargs)
        return (await core.search_products(1, query, filters=filters)).items

    for text in ("轻薄版", "晴空 黑色", "显示器", "monitor", a):
        assert [item.sku_id for item in await search(text)] == [a]
    assert not await search("显示器", store_id="shop-b")
    assert not await search("显示器", store_id="demo-store")
    assert not await search("显示器", "virtual", store_id="shop-a")
    assert not await search("显示器", max_price_minor=129999)
    assert not await search("显示器", attributes={"颜色": ["白色"]})
    assert not await search("鼠标")
    assert (await search("显示器", store_id="shop-b", in_stock=False))[0].available_quantity == 0


def test_http_default_wire_shape_and_cursor_binding(client):
    assert "supply_scope" not in CatalogFilters().model_dump(mode="json")

    def search(**options):
        return client.post(
            "/commerce/search",
            headers=AUTH_HEADERS,
            json={"owner_user_id": 1, "query": "显示器", "page_size": 2, **options},
        )

    mixed = search().json()
    assert mixed == search(filters={"supply_scope": "mixed"}).json()
    assert mixed["items"] == search(filters={"supply_scope": "virtual"}).json()["items"]
    assert not search(filters={"supply_scope": "merchant"}).json()["items"]
    assert search(filters={"supply_scope": "invalid"}).status_code == 422
    assert (
        search(filters={"supply_scope": "virtual"}, page_token=mixed["next_page_token"]).status_code
        == 422
    )
