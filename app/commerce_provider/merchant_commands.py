"""One durable receipt per actor and request, shared by all merchant commands."""

import json
from uuid import uuid4

from fastapi import HTTPException

from app.commerce_provider.core import request_hash, to_iso
from app.commerce_provider.fulfillment import transition
from app.commerce_provider.merchant_queries import inventory
from app.models.schemas.merchant import Draft, OrderAction, ProductEdit, Publish


def receipt(db, actor, key, digest=None, *, store):
    row = db.execute(
        "SELECT * FROM merchant_receipts WHERE actor_ref=? AND request_key=?", (actor, key)
    ).fetchone()
    if row:
        if json.loads(row["result"]).get("store_id", "demo-store") != store:
            return None
        if digest and row["digest"] != digest:
            raise HTTPException(409, "KEY_REUSED")
        return dict(json.loads(row["result"]), replayed=True)
    return None


def apply(db, core, actor, sku, body, now, store, label):
    if isinstance(body, OrderAction):
        return transition(db, core, actor, store, sku, body, now)
    if isinstance(body, Draft):
        cat = next(
            (
                c
                for c in core.catalog.registry_taxonomy().categories
                if c.category_id == body.category
            ),
            None,
        )
        if not cat or body.attributes.get(cat.variant_key) not in cat.variant_values:
            return {"error": "INVALID_VARIANT"}
        valid = {a.name: set(a.allowed_values) for a in cat.attributes}
        valid[cat.variant_key] = set(cat.variant_values)
        if any(
            k not in ("品牌", "系列") and v not in valid.get(k, ())
            for k, v in body.attributes.items()
        ):
            return {"error": "INVALID_ATTRIBUTE"}
        if db.execute("SELECT COUNT(*) FROM merchant_products").fetchone()[0] >= 1000:
            return {"error": "LIMIT"}
        sku = "SKU-M" + uuid4().hex[:20].upper()
        db.execute(
            "INSERT INTO merchant_products(sku_id,store_id,name,category_id,attributes,price,initial,cap,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                sku,
                store,
                body.name,
                body.category,
                json.dumps({**body.attributes, "店铺": label}, ensure_ascii=False),
                body.price,
                body.initial,
                body.cap,
                now,
            ),
        )
        return {"sku": sku, "listed": False, "revision": 1}
    rows = inventory(db, core, [sku], store)
    if not rows:
        return {"error": "NOT_FOUND"}
    item = rows[0]
    if isinstance(body, (Publish, ProductEdit)):
        if item["origin"] != "merchant":
            return {"error": "GENERATED_READ_ONLY"}
        if body.revision != item["revision"]:
            return {"error": "VERSION_CHANGED"}
        if isinstance(body, ProductEdit):
            db.execute(
                "UPDATE merchant_products SET name=?,price=?,cap=?,revision=revision+1 WHERE sku_id=? AND store_id=?",
                (body.name, body.price, body.cap, sku, store),
            )
            expire_quotes(db, now, sku)
            return {
                "sku": sku,
                "revision": item["revision"] + 1,
                "listed": item["listed"],
                "price": body.price,
            }
        if item["listed"] != body.listed:
            db.execute(
                "UPDATE merchant_products SET listed=?,revision=revision+1 WHERE sku_id=?",
                (body.listed, sku),
            )
            if not body.listed:
                expire_quotes(db, now, sku)
        return {
            "sku": sku,
            "listed": body.listed,
            "revision": body.revision + int(item["listed"] != body.listed),
        }
    qty = item["available"]
    if item["version"] != body.expected_version:
        return {"error": "VERSION_CHANGED"}
    if item["anomaly"]:
        return {"error": "NEGATIVE_BALANCE"}
    if db.execute(
        """SELECT 1 FROM stock_deltas d JOIN orders o USING(order_id)
    LEFT JOIN order_reservations r USING(order_id) WHERE d.sku_id=? AND o.status='awaiting_payment'
    AND COALESCE(julianday(r.expires_at),julianday(o.created_at)+?/86400.0)<=julianday(?) LIMIT 1""",
        (sku, core.reservation_ttl_seconds, now),
    ).fetchone():
        raise HTTPException(503, "EXPIRY_PENDING")
    if body.reason == "correction":
        orig = db.execute(
            """SELECT delta FROM stock_adjustments a WHERE adjustment_id=? AND sku_id=? AND reverses_id IS NULL AND NOT EXISTS(SELECT 1 FROM stock_adjustments WHERE reverses_id=a.adjustment_id)""",
            (body.reverses_id, sku),
        ).fetchone()
        if not orig or orig["delta"] != -body.delta:
            return {"error": "INVALID_REVERSAL"}
    elif (
        body.reverses_id is not None
        or not body.delta
        or (body.reason in ("restock", "gain")) != (body.delta > 0)
    ):
        return {"error": "INVALID_DIRECTION"}
    if qty + body.delta < 0:
        return {"error": "INSUFFICIENT_AVAILABLE"}
    ref = str(uuid4())
    db.execute(
        "INSERT INTO stock_adjustments VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (
            ref,
            sku,
            body.delta,
            body.reason,
            actor,
            qty,
            qty + body.delta,
            item["version"],
            item["version"] + 1,
            body.reverses_id,
            now,
        ),
    )
    return {
        "sku": sku,
        "adjustment_id": ref,
        "before_qty": qty,
        "after_qty": qty + body.delta,
        "version": item["version"] + 1,
    }


def expire_quotes(db, now, sku):
    db.execute(
        "UPDATE quotes SET expires_at=? WHERE status='open' AND expires_at>? AND quote_id IN (SELECT quote_id FROM quote_sellers WHERE sku_id=?)",
        (now, now, sku),
    )


async def execute(core, actor, key, sku, body, store, label):
    digest = request_hash([sku, body.model_dump()])
    previous = await core.database.read(lambda db: receipt(db, actor, key, digest, store=store))
    if previous:
        return previous
    await core._expire_reservations()

    def work(db):
        old = receipt(db, actor, key, digest, store=store)
        if old:
            return old
        now = to_iso(core.clock())
        result = apply(db, core, actor, sku, body, now, store, label)
        result.update(store_id=store, at=now, operation=type(body).__name__, actor=actor)
        db.execute(
            "INSERT INTO merchant_receipts VALUES(?,?,?,?,?)",
            (actor, key, digest, json.dumps(result), now),
        )
        return dict(result, replayed=False)

    return await core.database.write(work)
