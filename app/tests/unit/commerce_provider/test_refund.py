"""The provider's refund path, and the schema migration that unblocks it.

Background (found live, 2026-11-30): the refund mutation sets the order and
its payment to 'refunded', but the first schema's CHECK constraints admitted
only awaiting_payment/processing/paid/failed. Every refund therefore failed
inside the provider and surfaced as a 504 "unknown"; the purchase then sat on
"unknown" for good. No test had ever exercised the refund path.

Contract:
- A refund on a paid order flips BOTH rows to 'refunded' and returns a
  receipt; a repeat (same or new key) replays it and never refunds twice.
- A file created under the old schema is rebuilt in place at startup: both
  tables admit 'refunded' afterwards, every row survives, foreign keys hold,
  and a second startup is a no-op.
- A fresh file needs no rebuild.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from app.commerce_provider.api import create_app
from app.commerce_provider.catalog import VirtualCatalog
from app.commerce_provider.core import CommerceProviderCore
from app.commerce_provider.settings import CommerceProviderSettings
from app.commerce_provider.storage import SCHEMA, Database

AUTH = {"Authorization": "Bearer refund-token"}


def _settings(path: str) -> CommerceProviderSettings:
    return CommerceProviderSettings(
        host="unused",
        port=1,
        database_path=path,
        auth_token="refund-token",
        quote_ttl_seconds=300,
        faults_enabled=False,
    )


async def _paid_order(client: httpx.AsyncClient, owner: int = 1) -> dict[str, Any]:
    search = (
        await client.post(
            "/commerce/search", headers=AUTH, json={"owner_user_id": owner, "query": "显示器"}
        )
    ).json()
    sku = search["items"][0]["sku_id"]
    cart = (
        await client.post(
            "/commerce/cart/update",
            headers=AUTH,
            json={
                "owner_user_id": owner,
                "lines": [{"sku_id": sku, "quantity": 1}],
                "request_key": f"cart-{owner}",
            },
        )
    ).json()
    quote = (
        await client.post(
            "/commerce/checkout",
            headers=AUTH,
            json={
                "owner_user_id": owner,
                "cart_id": cart["cart_id"],
                "expected_cart_version": 1,
                "request_key": f"quote-{owner}",
            },
        )
    ).json()
    order = (
        await client.post(
            "/commerce/orders",
            headers=AUTH,
            json={
                "owner_user_id": owner,
                "quote_id": quote["quote_id"],
                "request_key": f"order-{owner}",
            },
        )
    ).json()
    payment = (
        await client.post(
            "/commerce/payments",
            headers=AUTH,
            json={
                "owner_user_id": owner,
                "order_id": order["order_id"],
                "request_key": f"pay-{owner}",
            },
        )
    ).json()
    paid = (
        await client.post(
            f"/commerce/payments/{payment['payment_id']}/sandbox-pay",
            headers=AUTH,
            json={"owner_user_id": owner, "request_key": f"sandbox-{owner}"},
        )
    ).json()
    assert paid["status"] == "paid"
    return {"order_id": order["order_id"], "payment_id": payment["payment_id"]}


async def test_refund_on_a_paid_order_succeeds_and_is_idempotent(tmp_path: Any) -> None:
    """The regression: this request used to fail the CHECK and return 504."""
    provider = create_app(_settings(str(tmp_path / "refund.sqlite3")))
    async with (
        provider.router.lifespan_context(provider),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=provider), base_url="http://provider"
        ) as client,
    ):
        ids = await _paid_order(client)

        first = await client.post(
            f"/commerce/orders/{ids['order_id']}/refund",
            headers=AUTH,
            json={"owner_user_id": 1, "request_key": "refund-1"},
        )
        assert first.status_code == 200, first.text
        receipt = first.json()
        assert receipt["status"] == "refunded"
        assert receipt["order_id"] == ids["order_id"]
        assert receipt["payment_id"] == ids["payment_id"]
        assert receipt["refund_id"] == "ref_" + ids["order_id"]

        # Same key replays the receipt; a NEW key is still one refund per order.
        for key in ("refund-1", "refund-2"):
            again = await client.post(
                f"/commerce/orders/{ids['order_id']}/refund",
                headers=AUTH,
                json={"owner_user_id": 1, "request_key": key},
            )
            assert again.status_code == 200, again.text
            assert again.json()["refund_id"] == "ref_" + ids["order_id"]

        refused = await client.post(
            f"/commerce/payments/{ids['payment_id']}/sandbox-pay",
            headers=AUTH,
            json={"owner_user_id": 1, "request_key": "pay-after-refund"},
        )
        assert refused.status_code == 422
        assert refused.json()["error"]["code"] == "rejected"
        historical = await client.post(
            f"/commerce/payments/{ids['payment_id']}/sandbox-pay",
            headers=AUTH,
            json={"owner_user_id": 1, "request_key": "sandbox-1"},
        )
        assert historical.status_code == 200
        assert historical.json()["status"] == "paid"

        order = (
            await client.get(
                f"/commerce/orders/{ids['order_id']}", headers=AUTH, params={"owner_user_id": 1}
            )
        ).json()
        assert order["status"] == "refunded"
        payment = (
            await client.get(
                f"/commerce/payments/{ids['payment_id']}", headers=AUTH, params={"owner_user_id": 1}
            )
        ).json()
        assert payment["status"] == "refunded"


async def test_refund_of_an_unpaid_order_is_rejected_not_unknown(tmp_path: Any) -> None:
    """A business refusal stays a 422, never a 504: it is definite."""
    provider = create_app(_settings(str(tmp_path / "unpaid.sqlite3")))
    async with (
        provider.router.lifespan_context(provider),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=provider), base_url="http://provider"
        ) as client,
    ):
        search = (
            await client.post(
                "/commerce/search", headers=AUTH, json={"owner_user_id": 1, "query": "显示器"}
            )
        ).json()
        cart = (
            await client.post(
                "/commerce/cart/update",
                headers=AUTH,
                json={
                    "owner_user_id": 1,
                    "lines": [{"sku_id": search["items"][0]["sku_id"], "quantity": 1}],
                    "request_key": "c",
                },
            )
        ).json()
        quote = (
            await client.post(
                "/commerce/checkout",
                headers=AUTH,
                json={
                    "owner_user_id": 1,
                    "cart_id": cart["cart_id"],
                    "expected_cart_version": 1,
                    "request_key": "q",
                },
            )
        ).json()
        order = (
            await client.post(
                "/commerce/orders",
                headers=AUTH,
                json={"owner_user_id": 1, "quote_id": quote["quote_id"], "request_key": "o"},
            )
        ).json()
        refused = await client.post(
            f"/commerce/orders/{order['order_id']}/refund",
            headers=AUTH,
            json={"owner_user_id": 1, "request_key": "r"},
        )
        assert refused.status_code == 422
        assert refused.json()["error"]["code"] == "rejected"


def _legacy_file(path: str) -> None:
    """A file written under the pre-fix schema, with one paid order in it."""
    legacy = SCHEMA.replace(", 'failed', 'refunded', 'expired'))", ", 'failed'))")
    assert "'refunded'" not in legacy, "legacy schema must not admit refunded"
    conn = sqlite3.connect(path)
    conn.executescript(legacy)
    conn.execute("INSERT INTO orders VALUES ('o_old', 7, 'q_old', 4200, 'CNY', 'paid', 't', 't')")
    conn.execute(
        "INSERT INTO payments VALUES ('pay_old', 7, 'o_old', 4200, 'CNY', 'paid', 't', 't')"
    )
    conn.execute("INSERT INTO stock_deltas VALUES ('SKU-1', 'o_old', -1, 't')")
    conn.commit()
    conn.close()


async def test_a_legacy_file_is_rebuilt_to_admit_refunded(tmp_path: Any) -> None:
    path = str(tmp_path / "legacy.sqlite3")
    _legacy_file(path)
    before = (
        sqlite3.connect(path)
        .execute("SELECT sql FROM sqlite_master WHERE name = 'orders'")
        .fetchone()[0]
    )
    assert "'refunded'" not in before

    await Database(path).startup()

    conn = sqlite3.connect(path)
    for table in ("orders", "payments"):
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
        assert "'refunded'" in sql, table
    # Every row survives the rebuild, including the child stock row.
    assert conn.execute("SELECT order_id, status FROM orders").fetchall() == [("o_old", "paid")]
    assert conn.execute("SELECT payment_id, status FROM payments").fetchall() == [
        ("pay_old", "paid")
    ]
    assert conn.execute("SELECT sku_id, order_id FROM stock_deltas").fetchall() == [
        ("SKU-1", "o_old")
    ]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert (
        conn.execute("SELECT name FROM sqlite_master WHERE name LIKE '%__rebuild'").fetchall() == []
    )
    # And the refund mutation the old schema refused now goes through.
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("UPDATE orders SET status = 'refunded' WHERE order_id = 'o_old'")
    conn.execute("UPDATE payments SET status = 'refunded' WHERE payment_id = 'pay_old'")
    conn.commit()


async def test_legacy_unpaid_order_expires_after_schema_upgrade(tmp_path: Any) -> None:
    path = str(tmp_path / "legacy-reservation.sqlite3")
    _legacy_file(path)
    catalog = VirtualCatalog()
    item = catalog.search(query="显示器", page_size=1).items[0]
    created = datetime(2026, 10, 29, tzinfo=UTC)
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE stock_releases")
    conn.execute("DROP TABLE order_reservations")
    conn.execute(
        "UPDATE orders SET status = 'awaiting_payment', created_at = ?, updated_at = ?",
        (created.isoformat(), created.isoformat()),
    )
    conn.execute("UPDATE payments SET status = 'awaiting_payment'")
    conn.execute("UPDATE stock_deltas SET sku_id = ?", (item.sku_id,))
    conn.commit()
    conn.close()

    class Clock:
        now = created + timedelta(seconds=899)

        def __call__(self) -> datetime:
            return self.now

    clock = Clock()
    database = Database(path)
    await database.startup()
    core = CommerceProviderCore(database, catalog, clock=clock)
    assert (
        await core.get_product(7, item.sku_id)
    ).available_quantity == item.available_quantity - 1
    clock.now += timedelta(seconds=1)
    assert (await core.get_status(7, "pay_old")).status == "expired"
    assert (await core.get_order(7, "o_old")).status == "expired"
    assert (await core.get_product(7, item.sku_id)).available_quantity == item.available_quantity


async def test_the_rebuild_runs_once_and_never_twice(tmp_path: Any) -> None:
    path = str(tmp_path / "idempotent.sqlite3")
    _legacy_file(path)
    await Database(path).startup()
    snapshot = [
        sqlite3.connect(path)
        .execute("SELECT sql FROM sqlite_master WHERE name = ?", (t,))
        .fetchone()[0]
        for t in ("orders", "payments")
    ]
    # A refund landing between starts must survive the second startup.
    conn = sqlite3.connect(path)
    conn.execute("UPDATE orders SET status = 'refunded' WHERE order_id = 'o_old'")
    conn.commit()
    conn.close()

    await Database(path).startup()

    conn = sqlite3.connect(path)
    assert [
        conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (t,)).fetchone()[0]
        for t in ("orders", "payments")
    ] == snapshot
    assert conn.execute("SELECT status FROM orders").fetchone()[0] == "refunded"
    assert conn.execute("SELECT COUNT(*) FROM stock_deltas").fetchone()[0] == 1


async def test_a_fresh_file_is_never_rebuilt(tmp_path: Any) -> None:
    path = str(tmp_path / "fresh.sqlite3")
    await Database(path).startup()
    conn = sqlite3.connect(path)
    for table in ("orders", "payments"):
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
        assert "'refunded'" in sql
    assert (
        conn.execute("SELECT name FROM sqlite_master WHERE name LIKE '%__rebuild'").fetchall() == []
    )


async def test_startup_is_safe_under_concurrent_starts(tmp_path: Any) -> None:
    """Two provider processes may start on one file; the rebuild must not
    race itself into a corrupted schema."""
    path = str(tmp_path / "concurrent.sqlite3")
    _legacy_file(path)
    await asyncio.gather(*(Database(path).startup() for _ in range(6)))
    conn = sqlite3.connect(path)
    for table in ("orders", "payments"):
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
        assert "'refunded'" in sql, table
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


async def test_refunded_round_trips_through_the_whole_provider(tmp_path: Any) -> None:
    """End to end over HTTP on a rebuilt legacy file: the old paid order can
    still be read, and a NEW order on the same file refunds cleanly."""
    path = str(tmp_path / "e2e.sqlite3")
    _legacy_file(path)
    provider = create_app(_settings(path))
    async with (
        provider.router.lifespan_context(provider),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=provider), base_url="http://provider"
        ) as client,
    ):
        old = await client.get("/commerce/orders/o_old", headers=AUTH, params={"owner_user_id": 7})
        assert old.status_code == 200 and old.json()["status"] == "paid"
        ids = await _paid_order(client, owner=8)
        refunded = await client.post(
            f"/commerce/orders/{ids['order_id']}/refund",
            headers=AUTH,
            json={"owner_user_id": 8, "request_key": "r-8"},
        )
        assert refunded.status_code == 200, refunded.text
        assert refunded.json()["status"] == "refunded"
