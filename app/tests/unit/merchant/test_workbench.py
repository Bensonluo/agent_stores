import asyncio
from datetime import timedelta

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.deps import get_current_user, get_db
from app.api.v1.merchant import router
from app.commerce_provider.api import create_app, lifespan
from app.commerce_provider.catalog import VirtualCatalog
from app.commerce_provider.core import CommerceProviderCore
from app.commerce_provider.errors import ProviderNotFoundError, ProviderRejectedError
from app.commerce_provider.merchant_api import bind
from app.commerce_provider.settings import CommerceProviderSettings
from app.config.settings import settings
from app.models.database.base import Base
from app.models.database.merchant import Favorite, Membership, MembershipEvent, MerchantStore
from app.models.database.user import User
from app.models.schemas.commerce import CartLineSelection, CatalogFilters
from app.services.merchant_members import assign


@pytest.fixture
async def store(tmp_path, monkeypatch):
    provider = create_app(
        CommerceProviderSettings(
            database_path=str(tmp_path / "stock.db"),
            merchant_token="private-test",
            merchant_write_enabled=True,
        )
    )
    async with lifespan(provider):
        core = provider.state.commerce_core
        dataset = await bind(core)
        assert dataset == await bind(core)
        engine = create_async_engine("sqlite+aiosqlite:///" + str(tmp_path / "users.db"))
        async with engine.begin() as conn:
            await conn.run_sync(
                lambda c: Base.metadata.create_all(
                    c,
                    tables=[
                        m.__table__
                        for m in (User, Membership, MerchantStore, Favorite, MembershipEvent)
                    ],
                )
            )
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as db:
            user = User(email="member@example.org", hashed_password="unused")
            db.add(user)
            await db.commit()
            await assign(db, user.id, dataset, "operator", "local")

        async def database():
            async with sessions() as session:
                yield session

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_current_user] = lambda: user
        app.dependency_overrides[get_db] = database
        for name, value in {
            "MERCHANT_TOKEN": "private-test",
            "MERCHANT_ENABLED": True,
            "MERCHANT_WRITE_ENABLED": True,
            "COMMERCE_PROVIDER_MODE": "external",
            "COMMERCE_PROVIDER_URL": "http://provider",
            "COMMERCE_EXTERNAL_PROVIDER_URL": "",
        }.items():
            monkeypatch.setattr(settings, name, value)
        client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client(transport=httpx.ASGITransport(app=provider), **kw),
        )
        async with client(
            transport=httpx.ASGITransport(app=app), base_url="http://app/merchant/"
        ) as api:
            yield api, core, user, sessions, dataset, app, provider
        await engine.dispose()


async def test_access(store, monkeypatch):
    api, core, user, sessions, dataset, app, provider = store
    r = await api.get("me")
    assert r.json()["write"] and "no-store" in r.headers["cache-control"]
    user.is_guest = True
    assert (await api.get("me")).status_code == 403
    user.is_guest = False
    for name, value in [
        ("COMMERCE_PROVIDER_MODE", "mock"),
        ("COMMERCE_EXTERNAL_PROVIDER_URL", "http://other"),
        ("MERCHANT_TOKEN", ""),
        ("MERCHANT_TOKEN", "wrong"),
    ]:
        with monkeypatch.context() as m:
            m.setattr(settings, name, value)
            assert (await api.get("me")).status_code == 503
    async with sessions() as db:
        await assign(db, user.id, dataset, "viewer", "local")
        assert not (await api.get("me")).json()["write"]
        await assign(db, user.id, dataset, "revoke", "local")
        user.is_admin = True
        r = await api.get("me")
        assert r.status_code == 403 and "no-store" in r.headers["cache-control"]
        await assign(db, user.id, dataset, "operator", "local")
        (await db.get(MerchantStore, "demo-store")).dataset_id = "wrong"
        await db.commit()
        assert (await api.get("me")).status_code == 503
    app.dependency_overrides[get_current_user] = lambda: None
    assert (await api.get("me")).status_code == 401


async def test_inventory(store):
    api, core, *_ = store
    assert len((await api.get("categories")).json()["items"]) >= 151
    path = "inventory?category=monitor&q=途胜%20Astro%20A0000&limit=2"
    a = (await api.get(path)).json()
    b = (await api.get(path + "&cursor=" + a["cursor"])).json()
    assert [r["available"] for r in a["items"] + b["items"]] == [12, 0, 24, 49]
    for sku in ["SKU-90000000", "SKU-00000033"]:
        r = await api.get("inventory/" + sku)
        assert (
            r.json()["items"][0]["available"] == (await core.get_product(1, sku)).available_quantity
        )
    assert (await api.put("favorites/SKU-00000033")).is_success
    assert (await api.get("overview")).json()["items"][0]["available"] == 0
    assert (await api.delete("favorites/SKU-00000033")).is_success
    assert not (await api.get("overview")).json()["items"]
    assert (await api.get("inventory?state=empty&limit=1")).json()["items"][0]["available"] == 0
    assert (await api.get("inventory?store_id=other")).status_code == 422


async def quote(core, sku, key, owner=1):
    cart = await core.update_cart_lines(
        owner, None, None, [CartLineSelection(sku_id=sku, quantity=1)], key + "cart"
    )
    return await core.prepare_checkout(owner, cart.cart_id, 1, key + "quote")


@pytest.mark.parametrize("outcome", ["expired", "failed", "paid", "refunded"])
async def test_orders(store, outcome):
    api, core, *_ = store
    sku = "SKU-00000032"
    q = await quote(core, sku, "a")
    order = await core.create_order(1, q.quote_id, "order")
    path = "orders/" + order.order_id
    res = await api.get(path)
    assert res.json()["status"] == "awaiting_payment" and res.json()["payment"] is None
    assert "owner" not in res.text and "source_query" not in res.text
    assert (await api.get("overview")).json()["counts"]["awaiting_payment"] == 1
    if outcome == "expired":
        later = core.clock() + timedelta(seconds=901)
        core.clock = lambda: later
    else:
        pay = await core.create_payment(1, order.order_id, "payment")
        if outcome == "failed":
            core.faults.enabled = True
            await core.faults.plan(
                kind="mock_pay", mode="processing_payment", target=pay.payment_id
            )
        await core.mock_pay(1, pay.payment_id, "pay")
        if outcome == "failed":
            assert (await api.get(path)).json()["status"] == "processing"
            await core.settle_payment(1, pay.payment_id, paid=False)
        if outcome == "refunded":
            await core.refund_order(1, order.order_id, "refund")
    result = (await api.get(path)).json()
    assert result["status"] == outcome and result["lines"][0]["unit_price_minor"] == 90500
    rows = (await api.get("movements?order_id=" + order.order_id)).json()["items"]
    assert sum(r["delta"] for r in rows) == (-1 if outcome == "paid" else 0)
    assert len((await api.get("orders?sku=" + sku)).json()["items"]) == 1


def headers(key):
    return {"Idempotency-Key": "merchant-test-" + key}


async def test_custom_and_generated(store):
    api, core, *_ = store
    draft = {
        "name": "枫叶灵动显示器",
        "category": "monitor",
        "attributes": {"品牌": "枫叶", "颜色": "白色"},
        "price": 49900,
        "initial": 3,
        "cap": 2,
    }
    r = await api.post("products", json=draft, headers=headers("product"))
    assert r.status_code == 200, r.text
    sku = r.json()["sku"]
    path = "inventory/" + sku + "/listing"
    assert (await api.post("products", json=draft, headers=headers("product"))).json()["sku"] == sku
    with pytest.raises(ProviderNotFoundError):
        await core.get_product(1, sku)
    assert (
        await api.post(path, json={"listed": True, "revision": 1}, headers=headers("list"))
    ).is_success
    results = (await core.search_products(1, "显示器")).items
    assert results[0].sku_id == sku and any(i.sku_id.startswith("SKU-0") for i in results)
    assert (await core.search_products(1, "枫叶灵动显示器")).items[0].sku_id == sku
    q = await quote(core, sku, "x")
    assert q.total_minor == 49900
    assert (
        await api.post(path, json={"listed": False, "revision": 2}, headers=headers("hide"))
    ).is_success
    assert sku not in {i.sku_id for i in (await core.search_products(1, "枫叶灵动显示器")).items}
    assert (await core.get_product(1, "SKU-00000032")).available_quantity == 12
    assert (
        await api.post(path, json={"listed": True, "revision": 3}, headers=headers("again"))
    ).is_success
    with pytest.raises(ProviderRejectedError):
        await core.create_order(1, q.quote_id, "invalid")
    order = await core.create_order(1, (await quote(core, sku, "y")).quote_id, "valid")
    payment = await core.create_payment(1, order.order_id, "init")
    await core.mock_pay(1, payment.payment_id, "payment")
    assert (await api.get("orders/" + order.order_id)).json()["lines"][0]["name"] == draft["name"]
    assert (await core.get_product(1, sku)).available_quantity == 2
    assert (await api.get("inventory?origin=merchant")).json()["items"][0]["available"] == 2
    assert (
        await api.post(
            "inventory/SKU-00000032/listing",
            json={"listed": False, "revision": 1},
            headers=headers("keep"),
        )
    ).status_code == 409


async def test_stock(store):
    api, core, user, sessions, dataset, *_ = store
    path = "inventory/SKU-00000033/adjustments"
    add = {"delta": 1, "reason": "restock", "expected_version": 0}
    other = CommerceProviderCore(core.database, VirtualCatalog())
    query = "途胜 Astro A0000 显示器 白色"
    assert not (await other.search_products(1, query)).items
    responses = await asyncio.gather(
        *(api.post(path, json=add, headers=headers("same")) for _ in range(2))
    )
    assert sorted(r.json()["replayed"] for r in responses) == [False, True]
    assert (await api.get("adjustment-receipt", headers=headers("same"))).json()["after_qty"] == 1
    assert (
        await api.post(path, json={**add, "delta": 2}, headers=headers("same"))
    ).status_code == 409
    assert (await api.post(path, json=add, headers=headers("stale"))).status_code == 409
    assert (await other.search_products(1, query)).items[0].available_quantity == 1
    q = await quote(core, "SKU-00000033", "race")
    take = {"delta": -1, "reason": "loss", "expected_version": 1}
    order, adj = await asyncio.gather(
        core.create_order(1, q.quote_id, "race-order"),
        api.post(path, json=take, headers=headers("take")),
        return_exceptions=True,
    )
    assert isinstance(order, ProviderRejectedError) == adj.is_success
    assert (await other.get_product(1, "SKU-00000033")).available_quantity == 0
    assert (
        await api.post(path, json={**take, "expected_version": 2}, headers=headers("negative"))
    ).status_code == 409
    async with sessions() as db:
        await assign(db, user.id, dataset, "viewer", "local")
    assert (await api.post(path, json=add, headers=headers("blocked"))).status_code == 403


async def test_reverse(store):
    api, core, *_ = store
    path = "inventory/SKU-00000033/adjustments"
    first = await api.post(
        path, json={"delta": 2, "reason": "restock", "expected_version": 0}, headers=headers("a")
    )
    rev = {
        "delta": -2,
        "reason": "correction",
        "expected_version": 1,
        "reverses_id": first.json()["adjustment_id"],
    }
    assert (await api.post(path, json=rev, headers=headers("b"))).json()["after_qty"] == 0
    rev["expected_version"] = 2
    assert (await api.post(path, json=rev, headers=headers("c"))).status_code == 409


async def test_commit_timeout_and_independent_versions(store, monkeypatch):
    api, core, user, sessions, dataset, app, provider = store
    original = core.database.write

    async def disconnect(work):
        result = await original(work)
        if isinstance(result, dict) and "adjustment_id" in result:
            raise httpx.ReadTimeout("reply lost")
        return result

    add = {"delta": 2, "reason": "restock", "expected_version": 0}
    path = "inventory/SKU-00000033/adjustments"
    with monkeypatch.context() as m:
        m.setattr(core.database, "write", disconnect)
        assert (await api.post(path, json=add, headers=headers("lost"))).status_code == 503
    assert (await api.get("adjustment-receipt", headers=headers("lost"))).json()["after_qty"] == 2
    assert (await api.post(path, json=add, headers=headers("lost"))).json()["replayed"]
    assert (await api.post(path.replace("33", "32"), json=add, headers=headers("other"))).is_success
    await core.database.startup()
    assert (
        await CommerceProviderCore(core.database, VirtualCatalog()).get_product(1, "SKU-00000033")
    ).available_quantity == 2
    monkeypatch.setattr(settings, "MERCHANT_WRITE_ENABLED", False)
    assert (await api.post(path, json=add, headers=headers("off"))).status_code == 403
    assert (await api.get("inventory/SKU-00000033")).json()["items"][0]["available"] == 2


async def test_adjust_after_quote(store):
    api, core, *_ = store
    q = await quote(core, "SKU-00000032", "q")
    assert (
        await api.post(
            "inventory/SKU-00000032/adjustments",
            json={"reason": "loss", "delta": -12, "expected_version": 0},
            headers=headers("deplete"),
        )
    ).is_success
    with pytest.raises(ProviderRejectedError):
        await core.create_order(1, q.quote_id, "out")
    assert not (await api.get("orders")).json()["items"]


async def test_auto_mint_after_listing_and_restart(store):
    api, core, *_ = store
    r = await api.post(
        "products",
        headers=headers("mint-draft"),
        json={
            "category": "monitor",
            "attributes": {"颜色": "灰色"},
            "name": "入驻样品",
            "initial": 2,
            "price": 39500,
            "cap": 1,
        },
    )
    sku = r.json()["sku"]
    assert (
        await api.post(
            "inventory/" + sku + "/listing",
            headers=headers("mint-list"),
            json={"revision": 1, "listed": True},
        )
    ).is_success
    await core.propose_category(
        1,
        request_key="choco",
        name="糖果巧克力",
        description="可可制品甜食",
        domain="food",
        attributes=[("类型", ["黑巧", "牛奶", "白巧", "夹心"])],
        variant_key="规格",
        variant_values=["45g", "100g", "250g", "礼盒"],
        base_price_minor=1500,
        source_query="private-sample-123",
    )
    item = (await core.search_products(1, "巧克力")).items[0]
    assert item.catalog_origin == "generated_category"
    assert "private-sample-123" not in (await api.get("categories")).text
    assert (await api.get("inventory/" + item.sku_id)).json()["items"][0]["origin"] == "generated"
    order = await core.create_order(
        1, (await quote(core, item.sku_id, "mint")).quote_id, "mint-order"
    )
    assert (await api.get("orders/" + order.order_id)).json()["seller"] == "demo-store"
    reopened = CommerceProviderCore(core.database, VirtualCatalog())
    await reopened.load_dynamic_categories()
    assert (
        await reopened.get_product(1, item.sku_id)
    ).available_quantity == item.available_quantity - 1
    assert (await reopened.get_product(1, sku)).available_quantity == 2
    assert (await reopened.get_product(1, "SKU-90000000")).available_quantity == 58


async def test_backlog_expires_in_batches(store):
    api, core, *_ = store

    def seed(db):
        for n in range(101):
            db.execute(
                "INSERT INTO orders VALUES (?,1,?,100,'CNY','awaiting_payment','2020-01-01','2020-01-01')",
                (str(n), str(n)),
            )
            db.execute(
                "INSERT INTO stock_deltas VALUES (?,?,-1,'2020-01-01')", (f"SKU-{n:08d}", str(n))
            )

    await core.database.write(seed)
    assert (await api.get("overview")).json()["backlog"] is True
    assert (await api.get("overview")).json()["backlog"] is False
    assert (
        await core.database.read(
            lambda db: db.execute("SELECT count(*) FROM stock_releases").fetchone()[0]
        )
        == 101
    )


def test_membership_migration(tmp_path):
    from importlib import import_module

    import sqlalchemy as sa
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    migration = import_module("migrations.versions.b7ac19423fa1_merchant_accounts")
    with sa.create_engine("sqlite:///" + str(tmp_path / "migration.db")).begin() as db:
        User.__table__.create(db)
        with Operations.context(MigrationContext.configure(db)):
            migration.upgrade()
            assert "merchant_memberships" in sa.inspect(db).get_table_names()
            migration.downgrade()
            assert sa.inspect(db).get_table_names() == ["users"]
            migration.upgrade()


def scoped(store_id, command=None):
    return {"X-Merchant-Store": store_id, **(headers(command) if command else {})}


async def onboard(api, user, store_id):
    user.is_admin = True
    response = await api.post(
        "admin/stores",
        json={"store_id": store_id, "display_name": "星河" + store_id, "operator_user_id": user.id},
    )
    assert response.status_code == 201, response.text
    user.is_admin = False


async def publish(api, store_id, price=15000, *, suffix=""):
    body = {
        "name": "同款高清显示器",
        "category": "monitor",
        "price": price,
        "initial": 2,
        "cap": 2,
        "attributes": {"品牌": "星河", "颜色": "黑色"},
    }
    draft = await api.post("products", headers=scoped(store_id, "create" + suffix), json=body)
    assert draft.is_success, draft.text
    sku = draft.json()["sku"]
    listing = await api.post(
        "inventory/" + sku + "/listing",
        headers=scoped(store_id, "list" + suffix),
        json={"listed": True, "revision": 1},
    )
    assert listing.is_success, listing.text
    return sku


async def test_store_access_and_product_revision(store):
    api, core, user, sessions, *_ = store
    assert (await api.get("admin/stores")).status_code == 403
    await onboard(api, user, "shop-a")
    assert len((await api.get("stores")).json()["items"]) == 2
    assert (await api.get("me")).status_code == 409
    assert (await api.get("me", headers=scoped("shop-x"))).status_code == 403
    assert (await api.get("inventory/SKU-00000032", headers=scoped("shop-a"))).status_code == 404
    sku = await publish(api, "shop-a")
    for constraint in ("origin=generated", "state=empty", "category=other"):
        page = await api.get(f"inventory?q={sku}&{constraint}", headers=scoped("shop-a"))
        assert page.is_success and not page.json()["items"]
    assert (await api.get("inventory/" + sku, headers=scoped("demo-store"))).status_code == 404
    assert (
        await api.get("adjustment-receipt", headers=scoped("demo-store", "create"))
    ).status_code == 404
    assert not (await api.get("overview", headers=scoped("demo-store"))).json()["items"]
    q = await quote(core, sku, "before")
    edit = {"price": 16300, "cap": 2, "name": "高清显示器", "revision": 2}
    for s, status in [("demo-store", 409), ("shop-a", 200)]:
        assert (
            await api.put("products/" + sku, json=edit, headers=scoped(s, "edit"))
        ).status_code == status
    with pytest.raises(ProviderRejectedError):
        await core.create_order(1, q.quote_id, "stale")
    assert (await core.get_product(1, sku)).unit_price_minor == 16300
    user.is_admin = True
    async with sessions() as db:
        viewer = User(email="viewer@example.org", hashed_password="unused")
        db.add(viewer)
        await db.commit()
    base = "admin/stores/shop-a/members/"
    assert (await api.put(base + str(user.id), json={"role": "revoke"})).status_code == 409
    assert (await api.put(base + str(viewer.id), json={"role": "viewer"})).is_success
    app = store[5]
    app.dependency_overrides[get_current_user] = lambda: viewer
    assert (await api.get("me")).json()["id"] == "shop-a"
    assert (await api.get("me", headers=scoped("demo-store"))).status_code == 403
    assert (
        await api.put("products/" + sku, json=edit, headers=headers("viewer"))
    ).status_code == 403
    app.dependency_overrides[get_current_user] = lambda: user
    assert (await api.put(base + str(viewer.id), json={"role": "revoke"})).is_success
    app.dependency_overrides[get_current_user] = lambda: viewer
    assert (await api.get("me")).status_code == 403


@pytest.mark.parametrize("outcome", ["paid", "refunded", "expired", "soldout"])
async def test_cross_store_purchase(store, outcome):
    api, core, user, *_ = store
    stores = ["shop-a", "shop-b"]
    prices = [19900, 15900]
    skus = []
    for sid, price in zip(stores, prices, strict=True):
        await onboard(api, user, sid)
        skus.append(await publish(api, sid, price))
    matches = (await core.search_products(1, "星河", sort="price_asc")).items
    offers = [i for i in matches if i.sku_id in skus]
    assert [i.attributes["商户"] for i in offers] == stores[::-1]
    assert skus[0] != skus[1]
    filtered = await core.search_products(1, "星河", filters=CatalogFilters(store_id="shop-b"))
    assert [item.sku_id for item in filtered.items] == [skus[1]]
    generated = await core.search_products(
        1, "显示器", filters=CatalogFilters(store_id="demo-store")
    )
    assert generated.items and all(item.sku_id not in skus for item in generated.items)
    selections = [CartLineSelection(sku_id=s, quantity=1) for s in skus + ["SKU-00000032"]]
    cart = await core.update_cart_lines(1, None, None, selections, "cart")
    q = await core.prepare_checkout(1, cart.cart_id, 1, "quote")
    if outcome == "soldout":
        change = {"delta": -2, "reason": "loss", "expected_version": 0}
        path = "inventory/" + skus[1] + "/adjustments"
        assert (
            await api.post(path, json=change, headers=scoped(stores[0], "cross"))
        ).status_code == 409
        assert (await api.post(path, json=change, headers=scoped(stores[1], "own"))).is_success
        with pytest.raises(ProviderRejectedError):
            await core.create_order(1, q.quote_id, "order")
        assert (await core.get_product(1, skus[0])).available_quantity == 2
        assert not (await api.get("orders", headers=scoped(stores[0]))).json()["items"]
        return
    o = await core.create_order(1, q.quote_id, "order")
    assert await core.create_order(1, q.quote_id, "order") == o
    assert (
        len(o.seller_orders) == 3 and sum(s.total_minor for s in o.seller_orders) == o.total_minor
    )
    assert (await core.get_order(1, o.order_id)).seller_orders == o.seller_orders
    if outcome == "expired":
        later = core.clock() + timedelta(seconds=901)
        core.clock = lambda: later
    else:
        pay = await core.create_payment(1, o.order_id, "payment")
        await core.mock_pay(1, pay.payment_id, "paid")
        if outcome == "refunded":
            await core.refund_order(1, o.order_id, "refund")
    await core.database.startup()
    for i, sid in enumerate(stores):
        h = scoped(sid)
        own = (await api.get("orders", headers=h)).json()["items"]
        assert len(own) == 1 and own[0]["total_minor"] == prices[i] and own[0]["status"] == outcome
        assert [line["sku_id"] for line in own[0]["lines"]] == [skus[i]]
        sub = own[0]["order_id"]
        assert sub != o.order_id
        assert (await api.get("orders/" + sub, headers=scoped(stores[1 - i]))).status_code == 404
        assert not (await api.get("orders?sku=" + skus[1 - i], headers=h)).json()["items"]
        moves = (await api.get("movements", headers=h)).json()["items"]
        assert {m["return_order"] or m["ref"] for m in moves} == {sub}
        assert len(moves) == (1 if outcome == "paid" else 2)
        assert (await core.get_product(1, skus[i])).available_quantity == (
            1 if outcome == "paid" else 2
        )


async def mixed_order(store, *, paid=True):
    api, core, user, *_ = store
    await onboard(api, user, "shop-a")
    sku = await publish(api, "shop-a")
    cart = await core.update_cart_lines(
        1,
        None,
        None,
        [CartLineSelection(sku_id=s, quantity=1) for s in [sku, "SKU-00000032"]],
        "cart",
    )
    q = await core.prepare_checkout(1, cart.cart_id, 1, "quote")
    o = await core.create_order(1, q.quote_id, "order")
    if paid:
        payment = await core.create_payment(1, o.order_id, "payment")
        await core.mock_pay(1, payment.payment_id, "paid")
    return o, {s.store_id: s.sub_id for s in o.seller_orders}, sku


async def act_on(api, sub, action, revision, *, key=None, seller="shop-a", **details):
    return await api.post(
        "orders/" + sub + "/actions",
        headers=scoped(seller, key or action + str(revision)),
        json={"action": action, "revision": revision, **details},
    )


async def test_payment_gate(store):
    _, subs, _ = await mixed_order(store, paid=False)
    assert (await act_on(store[0], subs["shop-a"], "accept", 0)).status_code == 409


async def test_overview_tasks_match_shop_queues_after_each_transition(store):
    from app.commerce_provider.sellers import request_return
    from app.models.schemas.commerce import ReturnRequest

    api, core, *_ = store
    order, subs, _ = await mixed_order(store)
    sub = subs["shop-a"]
    headers = scoped("shop-a")
    # A shop must see older actionable orders past the history's default seven days.
    later = core.clock() + timedelta(days=8)
    core.clock = lambda: later

    async def check(stage, overdue=0):
        home = (await api.get("overview", headers=headers)).json()
        report = (await api.get("dashboard", headers=headers)).json()
        assert home["tasks"] == report["tasks"] == ({stage: 1} if stage else {})
        assert home["overdue"] == report["overdue"] == overdue
        if stage:
            field = "after_sale" if stage in ("requested", "returning") else "fulfillment"
            orders = (await api.get("orders", headers=headers, params={field: stage})).json()
            assert [row["order_id"] for row in orders["items"]] == [sub]

    await check("pending", overdue=1)
    assert (await act_on(api, sub, "accept", 0)).is_success
    await check("accepted")
    assert (await act_on(api, sub, "ship", 1, carrier="模拟", tracking="SIM-01")).is_success
    await check("shipped")
    await request_return(
        core, 1, order.order_id, ReturnRequest(sub_id=sub, reason="quality", revision=2)
    )
    await check("requested")
    assert (await act_on(api, sub, "approve", 3)).is_success
    await check("returning")
    assert (await act_on(api, sub, "receive", 4)).is_success
    await check(None)
    other = (await api.get("overview", headers=scoped("demo-store"))).json()
    assert other["tasks"] == {"pending": 1} and other["overdue"] == 1


async def test_fulfillment(store):
    api, core, *_ = store
    _, subs, sku = await mixed_order(store)
    sub = subs["shop-a"]
    assert (await act_on(api, subs["demo-store"], "accept", 0)).status_code == 404
    assert (await act_on(api, sub, "complete", 0)).status_code == 409
    results = await asyncio.gather(
        *(act_on(api, sub, "accept", 0, key=f"request{i}") for i in range(2))
    )
    assert sorted(r.status_code for r in results) == [200, 409]
    assert (await act_on(api, sub, "ship", 1)).status_code == 422
    for replayed in (False, True):
        result = await act_on(api, sub, "ship", 1, carrier="模拟快递", tracking="SIM-1122")
        assert result.json()["replayed"] == replayed
    assert (
        await act_on(api, sub, "ship", 1, carrier="模拟快递", tracking="SIM-2244")
    ).status_code == 409
    assert (await act_on(api, sub, "complete", 2)).is_success
    await core.database.startup()
    rows = (await api.get("orders?fulfillment=completed", headers=scoped("shop-a"))).json()["items"]
    assert len(rows) == 1 and rows[0]["tracking"] == "SIM-1122" and rows[0]["revision"] == 3
    assert all(rows[0][f"{s}_at"] for s in ("accepted", "shipped", "completed"))
    other = (await api.get("orders", headers=scoped("demo-store"))).json()["items"][0]
    assert other["fulfillment"] == "pending" and not other["tracking"]
    assert (await core.get_product(1, sku)).available_quantity == 1


@pytest.mark.parametrize("outcome", ["receive", "write_off", "cancel"])
async def test_store_returns(store, outcome):
    from app.commerce_provider.sellers import request_return
    from app.models.schemas.commerce import ReturnRequest

    api, core, *_ = store
    order, subs, sku = await mixed_order(store)
    sub = subs["shop-a"]
    rev = 0
    if outcome != "cancel":
        assert (await act_on(api, sub, "accept", 0)).is_success
        assert (await act_on(api, sub, "ship", 1, carrier="模拟", tracking="SIM-01")).is_success
        rev = 2
    body = ReturnRequest(sub_id=sub, reason="quality", revision=rev)
    with pytest.raises(ProviderRejectedError):
        await request_return(core, 99, order.order_id, body)
    for _ in range(2):
        await request_return(core, 1, order.order_id, body)
    assert (await act_on(api, sub, "approve", rev + 1, seller="demo-store")).status_code == 404
    assert (await act_on(api, sub, "complete" if rev else "accept", rev + 1)).status_code == 409
    assert (await act_on(api, sub, "reject", rev + 1, rejection="请核对")).is_success
    await request_return(core, 1, order.order_id, body.model_copy(update={"revision": rev + 2}))
    rev += 3
    with pytest.raises(ProviderRejectedError):
        await core.refund_order(1, order.order_id, "full")
    assert (await act_on(api, sub, "approve", rev)).is_success
    if outcome != "cancel":
        assert (await core.get_product(1, sku)).available_quantity == 1
        for _ in range(2):
            assert (await act_on(api, sub, outcome, rev + 1)).is_success
        assert (await act_on(api, sub, outcome, rev + 1, key="another")).status_code == 409
    assert (await core.get_product(1, sku)).available_quantity == (
        1 if outcome == "write_off" else 2
    )
    with pytest.raises(ProviderRejectedError):
        await core.refund_order(1, order.order_id, "another-full")
    rows = (await api.get("orders?status=refunded", headers=scoped("shop-a"))).json()["items"]
    assert len(rows) == 1 and rows[0]["total_minor"] == 15000
    assert rows[0]["after_sale"] == "refunded"
    moves = (await api.get("movements?order_id=" + sub, headers=scoped("shop-a"))).json()["items"]
    assert sum(m["reason"] == "return" for m in moves) == int(outcome != "write_off")
    other = subs["demo-store"]
    assert (await core.get_order(1, order.order_id)).status == "paid"
    assert (await act_on(api, other, "accept", 0, seller="demo-store")).is_success
    await request_return(
        core, 1, order.order_id, ReturnRequest(sub_id=other, revision=1, reason="other")
    )
    assert (await act_on(api, other, "approve", 2, seller="demo-store")).is_success
    assert (await core.get_order(1, order.order_id)).status == "refunded"


async def test_dashboard_period_and_queues(store):
    from app.commerce_provider.sellers import request_return
    from app.models.schemas.commerce import ReturnRequest

    api, core, *_ = store
    order, subs, sku = await mixed_order(store)

    async def report(days=7, shop="shop-a"):
        res = await api.get("dashboard", params={"days": days}, headers=scoped(shop))
        assert res.is_success, res.text
        return res.json()

    assert (await api.get("dashboard?days=32", headers=scoped("shop-a"))).status_code == 422
    data = await report()
    assert data["totals"] == {
        "gross": 15000,
        "net": 15000,
        "orders": 1,
        "units": 1,
        "refunds": 0,
        "refund_orders": 0,
        "estimated": 0,
    }
    assert data["tasks"] == {"pending": 1}
    assert data["checked"] == data["low"] == 1 and data["alerts"][0]["available"] == 1
    assert data["top"][0]["sku"] == sku and len(data["top"]) == 1
    sub = subs["shop-a"]
    later = core.clock() + timedelta(days=1)
    core.clock = lambda: later
    await request_return(
        core, 1, order.order_id, ReturnRequest(sub_id=sub, reason="other", revision=0)
    )
    assert (await report())["tasks"] == {"requested": 1}
    assert (await act_on(api, sub, "approve", 1)).is_success
    data = await report(1)
    assert data["totals"]["net"] == -15000 and not data["top"] and not data["tasks"]
    assert data["alerts"][0]["available"] == 2
    await core.database.startup()
    for days in [7, 31]:
        data = await report(days)
        assert data["totals"]["net"] == 0 and data["totals"]["refund_orders"] == 1
        assert (
            len(data["daily"]) == days
            and data["daily"][-2]["gross"] == 15000
            and data["daily"][-1]["refunds"] == 15000
        )
    demo = await report(7, "demo-store")
    assert (
        demo["totals"]["net"] == order.total_minor - 15000
        and demo["top"][0]["sku"] == "SKU-00000032"
    )
    assert sku not in str(demo)


async def test_dashboard_full_refund_and_zero_stock(store):
    api, core, *_ = store
    order, _, sku = await mixed_order(store)
    await core.refund_order(1, order.order_id, "full")
    h = scoped("shop-a")
    stock = (await api.get("inventory/" + sku, headers=h)).json()["items"][0]
    assert stock["available"] == 2
    assert (
        await api.post(
            f"inventory/{sku}/adjustments",
            headers=scoped("shop-a", "loss"),
            json={"delta": -2, "reason": "loss", "expected_version": stock["version"]},
        )
    ).is_success
    data = (await api.get("dashboard", headers=h)).json()
    assert data["totals"]["net"] == 0 and data["totals"]["refunds"] == 15000
    assert data["empty"] == 1 and data["alerts"][0]["available"] == 0


def test_seller_specific_requests_never_authorize_whole_cart(monkeypatch):
    from app.services.commerce.capabilities import public_capability_overview
    from app.services.commerce.conversation import refund_requires_clarification

    for text in ("帮我退星河店的商品", "这个子单退款", "refund the items from one seller"):
        assert refund_requires_clarification(text)
    for key, value in (
        ("MERCHANT_ENABLED", True),
        ("MERCHANT_WRITE_ENABLED", True),
        ("COMMERCE_PROVIDER_MODE", "external"),
        ("COMMERCE_EXTERNAL_PROVIDER_URL", ""),
    ):
        monkeypatch.setattr(settings, key, value)
    assert "申请本店售后" in public_capability_overview(english=False)
    assert "one seller" in public_capability_overview(english=True)


async def test_relevance_stable_pages_price_override_and_generated_stream(store):
    api, core, user, *_ = store
    original = await core.search_products(1, "显示器", page_size=12)
    await onboard(api, user, "shop-a")
    await onboard(api, user, "shop-b")
    cheaper = await publish(api, "shop-a", price=17000)
    other = await publish(api, "shop-b", price=26000)
    # Cheaper offer wins a relevance tie despite being published first.
    exact = await core.search_products(1, "同款高清显示器")
    assert [i.sku_id for i in exact.items[:2]] == [cheaper, other]
    assert exact.items[0].ranking_signals == ["exact", "stock"]
    assert (await core.search_products(1, other)).items[0].sku_id == other
    for sort, first in (("price_asc", cheaper), ("price_desc", other), ("newest", other)):
        explicit = await core.search_products(1, "星河", sort=sort)
        assert explicit.items[0].sku_id == first
        assert "ranking_signals" not in explicit.items[0].model_dump()
    filtered = await core.search_products(
        1, "显示器", filters=CatalogFilters(max_price_minor=18000, attributes={"颜色": ["黑色"]})
    )
    assert cheaper in {i.sku_id for i in filtered.items}
    assert other not in {i.sku_id for i in filtered.items}
    assert {"attributes", "budget"} <= set(
        next(i.ranking_signals for i in filtered.items if i.sku_id == cheaper)
    )
    pages, token = [], None
    for _ in range(4):
        page = await core.search_products(1, "显示器", page_size=3, page_token=token)
        pages.extend(page.items)
        token = page.next_page_token
    combined = await core.search_products(1, "显示器", page_size=12)
    assert pages == combined.items and len({i.sku_id for i in pages}) == len(pages)
    virtual = [i for i in pages if i.sku_id not in {cheaper, other}]
    assert 0 < len(virtual) < len(pages)
    assert [i.model_dump(exclude={"ranking_signals"}) for i in virtual] == [
        i.model_dump() for i in original.items[: len(virtual)]
    ]
    # Even a mixed catalog leaves other searches byte-for-byte unchanged.
    isolated = await core.search_products(
        1, "显示器", filters=CatalogFilters(store_id="demo-store"), page_size=12
    )
    assert isolated.items == original.items
    assert all(not i.ranking_signals for i in isolated.items)
    assert (
        await api.post(
            "inventory/" + cheaper + "/adjustments",
            headers=scoped("shop-a", "out"),
            json={"delta": -2, "reason": "loss", "expected_version": 0},
        )
    ).is_success
    result = await core.search_products(1, "星河", filters=CatalogFilters(in_stock=False))
    assert [i.sku_id for i in result.items[:2]] == [other, cheaper]
    assert "stock" not in result.items[1].ranking_signals
    assert cheaper not in {
        i.sku_id for i in (await core.search_products(1, "同款高清显示器")).items
    }


async def test_similar_offers_rotate_stores_across_pages(store):
    api, core, user, *_ = store
    await onboard(api, user, "shop-a")
    await onboard(api, user, "shop-b")
    first = await publish(api, "shop-a", price=17000)
    second = await publish(api, "shop-a", price=18000, suffix="-second")
    other = await publish(api, "shop-b", price=19000)
    page = await core.search_products(1, "星河", page_size=1)
    assert page.items[0].sku_id == first and page.next_page_token
    page2 = await core.search_products(1, "星河", page_size=1, page_token=page.next_page_token)
    assert page2.items[0].sku_id == other
    price_order = await core.search_products(1, "星河", sort="price_asc")
    assert [i.sku_id for i in price_order.items[:3]] == [first, second, other]


async def test_conversion_cohorts_per_shop_and_replay(store):
    api, core, user, *_ = store

    async def metrics(shop, days=7):
        res = await api.get("dashboard", params={"days": days}, headers=scoped(shop))
        assert res.is_success
        return res.json()["funnel"]

    await onboard(api, user, "shop-a")
    await onboard(api, user, "shop-b")
    a = await publish(api, "shop-a")
    b = await publish(api, "shop-b")
    assert not (await metrics("shop-a"))["products"]
    # Search alone is never an impression. Retry, repeated SKU and source are deduplicated.
    await core.search_products(1, "显示器")
    await asyncio.gather(*(core.record_impressions(1, [a, a], "search") for _ in range(3)))
    await core.record_impressions(2, [a], "search")
    await core.record_impressions(1, [a], "shelf")
    assert (await metrics("shop-a"))["views"] == 3
    assert (await metrics("shop-b"))["views"] == 0

    def lines(n):
        return [CartLineSelection(sku_id=a, quantity=n), CartLineSelection(sku_id=b, quantity=1)]

    cart = await core.update_cart_lines(1, None, None, lines(1), "first")
    assert cart == await core.update_cart_lines(1, None, None, lines(1), "first")
    for version, n in enumerate([1, 2, 1], 1):
        cart = await core.update_cart_lines(1, cart.cart_id, version, lines(n), f"edit-{version}")
    quote_view = await core.prepare_checkout(1, cart.cart_id, cart.cart_version, "q")
    order = await core.create_order(1, quote_view.quote_id, "o")
    assert (await metrics("shop-a"))["converted"] == 0
    pay = await core.create_payment(1, order.order_id, "p")
    await core.mock_pay(1, pay.payment_id, "paid")
    await core.mock_pay(1, pay.payment_id, "paid")
    report = await metrics("shop-a")
    product = report.pop("products")[0]
    assert report == {
        "views": 3,
        "searches": 2,
        "shelf": 1,
        "visitors": 2,
        "cart_visitors": 1,
        "cart_units": 2,
        "buyers": 1,
        "reached_cart": 1,
        "converted": 1,
    }
    assert product == dict(report, name="同款高清显示器", sku=a)
    later = core.clock() + timedelta(seconds=1)
    core.clock = lambda: later
    await core.record_impressions(1, [b], "search")
    direct = await metrics("shop-b")
    assert direct["buyers"] == direct["cart_visitors"] == direct["visitors"] == 1
    assert direct["converted"] == direct["reached_cart"] == 0
    assert direct["products"][0]["sku"] == b
    assert (await metrics("demo-store"))["products"] == []
    await core.refund_order(1, order.order_id, "refund")
    await core.database.startup()
    assert (await metrics("shop-a"))["converted"] == 1
    tomorrow = later + timedelta(days=1)
    core.clock = lambda: tomorrow
    await core.record_impressions(1, [a], "search")
    today = await metrics("shop-a", 1)
    assert today["views"] == 1 and not today["converted"]
    week = await metrics("shop-a")
    assert (week["views"], week["visitors"], week["converted"]) == (4, 2, 1)
    later_month = tomorrow + timedelta(days=33)
    core.clock = lambda: later_month
    await core.record_impressions(1, [a], "search")
    assert await core.database.read(
        lambda db: tuple(
            db.execute(
                "SELECT (SELECT count(*) FROM product_views), (SELECT count(*) FROM product_adds),"
                " (SELECT count(*) FROM order_paid_at)"
            ).fetchone()
        )
    ) == (1, 0, 1)


async def test_conversion_does_not_cross_carts_or_products(store):
    api, core, *_ = store
    sku = "SKU-00000032"
    old = await quote(core, sku, "old")
    await core.record_impressions(1, [sku], "search")
    await quote(core, sku, "new")
    different = next(i for i in (await core.search_products(1, "显示器")).items if i.sku_id != sku)
    await quote(core, different.sku_id, "different")
    order = await core.create_order(1, old.quote_id, "ordered")
    payment = await core.create_payment(1, order.order_id, "payment")
    await core.mock_pay(1, payment.payment_id, "paid")
    f = (await api.get("dashboard")).json()["funnel"]
    assert f["cart_units"] == 3 and f["cart_visitors"] == 1
    assert f["reached_cart"] == f["buyers"] == 1
    assert f["converted"] == 0


async def test_shop_advisor_scoped_read_only_and_untrusted_model_output(store):
    from types import SimpleNamespace

    from app.api.v1.merchant import advisor_model

    api, core, user, _, _, app, _ = store
    await onboard(api, user, "shop-a")
    await onboard(api, user, "shop-b")
    sku = await publish(api, "shop-a")
    other = await publish(api, "shop-b")
    await core.record_impressions(9, [sku], "search")
    called = []

    async def generate(messages):
        called.append(messages[-1].content)
        return SimpleNamespace(content='{"index":99,"sku":"other","action":"edit"}')

    app.dependency_overrides[advisor_model] = lambda: SimpleNamespace(generate=generate)

    async def ask(store_id, question):
        response = await api.post(
            "assistant", headers=scoped(store_id), json={"question": question, "use_model": True}
        )
        assert response.status_code == 200, response.text
        return response.json()

    a = await ask("shop-a", "怎么提高加购？")
    assert a["items"][0]["sku"] == sku and a["items"][0]["reason"] == "interest"
    assert a["source"] == "fallback" and other not in str(a)
    b = await ask("shop-b", "曝光情况")
    assert b["items"][0]["sku"] == other and b["items"][0]["reason"] == "unseen"
    assert sku not in str(b) and b["summary"]["visitors"] == 0
    assert len(called) == 2 and all(
        "SKU" not in t and "shop-" not in t and "加购" not in t for t in called
    )
    assert (await core.get_product(1, sku)).available_quantity == 2
    assert (
        await api.post(
            "assistant", headers=scoped("shop-a"), json={"question": "库存", "store": "shop-b"}
        )
    ).status_code == 422


async def test_whole_and_seller_refunds_post_the_same_stock_once(store):
    api, core, *_ = store
    order, _, sku = await mixed_order(store)
    first = await core.refund_order(1, order.order_id, "refund-all")
    assert await core.refund_order(1, order.order_id, "refund-all") == first
    assert await core.refund_order(1, order.order_id, "other-refund") == first
    await core.database.startup()
    closed = await core.get_order(1, order.order_id)
    assert closed.status == "refunded" and len(closed.seller_orders) == 2
    for seller in closed.seller_orders:
        assert seller.after_sale == "refunded" and seller.cancel_reason is None
        h = scoped(seller.store_id)
        history = (await api.get("movements?order_id=" + seller.sub_id, headers=h)).json()["items"]
        assert len(history) == 2 and sum(m["delta"] for m in history) == 0
        assert sum(m["reason"] == "return" for m in history) == 1
        totals = (await api.get("dashboard", headers=h)).json()["totals"]
        assert totals["net"] == 0 and totals["refunds"] == seller.total_minor
    assert (await core.get_product(1, sku)).available_quantity == 2


async def test_legacy_refund_replay_does_not_guess_a_physical_return(store):
    _, core, *_ = store
    order, _, sku = await mixed_order(store)

    def legacy(db):
        for table in ("orders", "payments"):
            db.execute(f"UPDATE {table} SET status='refunded' WHERE order_id=?", (order.order_id,))

    await core.database.write(legacy)
    await core.database.startup()
    await core.refund_order(1, order.order_id, "historical")
    assert (await core.get_product(1, sku)).available_quantity == 1
    assert not await core.database.read(
        lambda db: db.execute("SELECT * FROM return_stock").fetchone()
    )


@pytest.mark.parametrize("reason", ["out_of_stock", "cannot_deliver"])
async def test_cancel_one_unshipped_store_without_touching_other_shipment(store, reason):
    api, core, *_ = store
    order, subs, sku = await mixed_order(store)
    sub, other = subs["shop-a"], subs["demo-store"]
    assert (await act_on(api, sub, "cancel", 0, key="missing-reason")).status_code == 422
    assert (await act_on(api, sub, "accept", 0)).is_success
    assert (await act_on(api, other, "accept", 0, seller="demo-store")).is_success
    assert (
        await act_on(api, other, "ship", 1, seller="demo-store", carrier="配送", tracking="T-001")
    ).is_success
    assert (
        await act_on(api, other, "cancel", 2, seller="demo-store", cancel_reason=reason)
    ).status_code == 409
    with pytest.raises(ProviderRejectedError):
        await core.refund_order(1, order.order_id, "already-shipped")
    assert (await core.get_product(1, sku)).available_quantity == 1
    for replay in (False, True):
        result = await act_on(api, sub, "cancel", 1, cancel_reason=reason)
        assert result.is_success, result.text
        assert result.json()["replayed"] == replay
    assert (await act_on(api, sub, "cancel", 2, cancel_reason=reason)).status_code == 409
    view = await core.get_order(1, order.order_id)
    assert view.status == "paid"
    progress = {x.store_id: x for x in view.seller_orders}
    assert (
        progress["shop-a"].cancel_reason == reason and progress["shop-a"].after_sale == "refunded"
    )
    assert (
        progress["demo-store"].tracking == "T-001" and progress["demo-store"].after_sale == "none"
    )
    stock = (await api.get("inventory/" + sku, headers=scoped("shop-a"))).json()["items"][0]
    assert stock["available"] == 2 and stock["listed"] == (reason != "out_of_stock")
    if reason == "out_of_stock":
        with pytest.raises(ProviderNotFoundError):
            await core.get_product(1, sku)
    assert (await act_on(api, other, "complete", 2, seller="demo-store")).is_success
    report = (await api.get("dashboard", headers=scoped("shop-a"))).json()
    assert (
        not report["tasks"]
        and report["totals"]["net"] == 0
        and report["totals"]["refunds"] == 15000
    )


async def test_acceptance_timeout_requires_buyer_consent_and_current_revision(store):
    from app.commerce_provider.sellers import request_return
    from app.models.schemas.commerce import ReturnRequest

    api, core, *_ = store
    order, subs, sku = await mixed_order(store)
    sub = subs["shop-a"]
    body = ReturnRequest(sub_id=sub, reason="acceptance_timeout", revision=0)
    h = scoped("shop-a")
    with pytest.raises(ProviderRejectedError):
        await request_return(core, 1, order.order_id, body)
    assert (await api.get("dashboard", headers=h)).json()["overdue"] == 0
    later = core.clock() + timedelta(hours=24)
    core.clock = lambda: later
    assert (await api.get("dashboard", headers=h)).json()["overdue"] == 1
    due = (await api.get("orders?fulfillment=overdue&days=1", headers=h)).json()["items"]
    assert len(due) == 1 and due[0]["order_id"] == sub and due[0]["acceptance_overdue"]
    assert (await core.get_product(1, sku)).available_quantity == 1
    assert all(
        s.acceptance_overdue for s in (await core.get_order(1, order.order_id)).seller_orders
    )
    with pytest.raises(ProviderRejectedError):
        await request_return(core, 2, order.order_id, body)
    assert (await act_on(api, subs["demo-store"], "accept", 0, seller="demo-store")).is_success
    with pytest.raises(ProviderRejectedError):
        await request_return(
            core, 1, order.order_id, body.model_copy(update={"sub_id": subs["demo-store"]})
        )
    for _ in range(2):
        closed = await request_return(core, 1, order.order_id, body)
        assert closed.status == "paid"
        assert not any(s.acceptance_overdue for s in closed.seller_orders)
        assert (
            next(s for s in closed.seller_orders if s.sub_id == sub).cancel_reason
            == "acceptance_timeout"
        )
    assert (await core.get_product(1, sku)).available_quantity == 2
    assert (await api.get("dashboard", headers=h)).json()["overdue"] == 0


async def test_racing_cancel_and_ship_only_one_can_win(store):
    api, core, *_ = store
    order, subs, sku = await mixed_order(store)
    sub = subs["shop-a"]
    assert (await act_on(api, sub, "accept", 0)).is_success
    cancel, ship = await asyncio.gather(
        act_on(api, sub, "cancel", 1, cancel_reason="cannot_deliver"),
        act_on(api, sub, "ship", 1, carrier="配送", tracking="T-222"),
    )
    assert sorted([cancel.status_code, ship.status_code]) == [200, 409]
    assert (await core.get_product(1, sku)).available_quantity == (2 if cancel.is_success else 1)
    view = await core.get_order(1, order.order_id)
    row = next(s for s in view.seller_orders if s.sub_id == sub)
    assert (row.after_sale == "refunded") == cancel.is_success
    assert (row.fulfillment == "shipped") == ship.is_success
