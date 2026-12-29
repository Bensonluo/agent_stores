"""Bounded merchant projections. No visitor identities or conversation payloads."""

import json
from datetime import UTC, datetime, time, timedelta
from itertools import islice

from fastapi import HTTPException

from app.commerce_provider.catalog import EXTRA_MODELS_PER_PAIR, EXTRA_SKU_START, VARIANTS_PER_MODEL
from app.commerce_provider.core import request_hash, to_iso
from app.commerce_provider.errors import ProviderNotFoundError
from app.commerce_provider.inventory import canonical, merchant_item, product
from app.commerce_provider.sellers import ACCEPTANCE_OVERDUE


def inventory(db, core, keys, store):
    if not keys:
        return []
    marks = ",".join("?" for _ in keys)
    sums = {
        r["sku_id"]: r
        for r in db.execute(
            f"""SELECT m.sku_id,sum(delta) net,
      sum(CASE WHEN m.kind='adjust' THEN delta ELSE 0 END) adjusted,
      sum(CASE WHEN m.kind='reserve' AND o.status='awaiting_payment' THEN -delta ELSE 0 END) held,
      sum(CASE WHEN m.kind='reserve' AND o.status='processing' THEN -delta ELSE 0 END) processing
      FROM stock_movements_v m LEFT JOIN orders o ON m.kind='reserve' AND o.order_id=m.ref
      WHERE m.sku_id IN ({marks}) GROUP BY m.sku_id""",
            keys,
        )
    }
    versions = dict(
        db.execute(f"SELECT sku_id,version FROM stock_versions WHERE sku_id IN ({marks})", keys)
    )
    listings = {
        r["sku_id"]: r
        for r in db.execute(f"SELECT * FROM merchant_products WHERE sku_id IN ({marks})", keys)
    }
    items = []
    for k in keys:
        if k in listings:
            if listings[k]["store_id"] != store:
                continue
        elif store != "demo-store" or k.startswith("SKU-M"):
            continue
        try:
            base = (
                merchant_item(listings[k], 0)
                if k in listings
                else product(db, core.catalog, k, include_hidden=True)
            )
        except ProviderNotFoundError:
            continue
        s = dict(sums.get(k, {}))
        qty = base.available_quantity + s.get("net", 0)
        listing = listings.get(k)
        items.append(
            {
                "store_id": store,
                "sku": k,
                "name": base.name,
                "category": base.category_id,
                "attributes": base.attributes,
                "price": base.unit_price_minor,
                "cap": base.max_order_quantity,
                "initial": base.available_quantity,
                "available": max(qty, 0),
                "anomaly": qty < 0,
                "adjusted": s.get("adjusted", 0),
                "held": s.get("held", 0),
                "processing": s.get("processing", 0),
                "version": versions.get(k, 0),
                "origin": "merchant" if listing else "generated",
                "listed": bool(listing["listed"]) if listing else True,
                "revision": listing["revision"] if listing else 0,
            }
        )
    return items


def candidates(c, category, start):
    for extra in (False, True):
        width = EXTRA_MODELS_PER_PAIR if extra else c.models_per_pair
        offset = EXTRA_SKU_START if extra else 0
        for pair in range(max(0, (start - offset) // (width * VARIANTS_PER_MODEL)), c.pair_count):
            cat = c._category_of_pair(pair)
            if category and category != cat.category_id:
                continue
            if extra and not c._supports_extra_models(cat):
                continue
            count = len(cat.brand_styles) if cat.brand_styles else width
            lo = offset + pair * width * VARIANTS_PER_MODEL
            yield from range(max(start, lo), lo + count * VARIANTS_PER_MODEL)


def browse(db, core, p, store):
    c = core.catalog
    q = p.q.strip().casefold()

    def matches(item):
        available = item["available"]
        return (
            (not p.category or p.category == item["category"])
            and (not p.origin or p.origin == item["origin"])
            and (p.state != "empty" or available == 0)
            and (p.state != "low" or 0 < available <= 5)
        )

    if q.startswith("sku-"):
        rows = inventory(db, core, [canonical(q)], store)
        return {"items": [row for row in rows if matches(row)], "cursor": None}
    digest = request_hash(
        [
            store,
            q,
            p.category,
            p.origin,
            p.state,
            c.taxonomy_version,
            c.dynamic_category_count,
            p.limit,
        ]
    )[:16]
    cursor = p.cursor or digest + ".0"
    token, _, offset = cursor.partition(".")
    if token != digest or not offset.isascii() or not offset.isdigit() or len(offset) > 9:
        raise HTTPException(409, "STALE_PAGE")
    start = int(offset)
    candidates_page = []
    if p.origin != "generated":
        candidates_page = [
            (r["rowid"], r["sku_id"])
            for r in db.execute(
                "SELECT rowid,sku_id FROM merchant_products WHERE store_id=? AND rowid>=? AND (?='' OR category_id=?) ORDER BY rowid LIMIT 513",
                (store, start, p.category, p.category),
            )
        ]
    if store == "demo-store" and p.origin != "merchant" and len(candidates_page) < 513:
        candidates_page.extend(
            (100000000 + n, c.sku_id(n))
            for n in islice(
                candidates(c, p.category, max(0, start - 100000000)), 513 - len(candidates_page)
            )
        )
    positions = {k: i for i, k in candidates_page}
    out = []
    end = candidates_page[-1][0] if len(candidates_page) > 512 else None
    for item in inventory(db, core, [k for _, k in candidates_page[:512]], store):
        text = " ".join([item["name"], *item["attributes"].values()]).casefold()
        if not all(t in text for t in q.split()):
            continue
        if not matches(item):
            continue
        if len(out) >= p.limit:
            end = positions[item["sku"]]
            break
        out.append(item)
    return {"items": out, "cursor": f"{digest}.{end}" if end is not None else None}


def focus(db, core, favorites, store):
    recent = []
    for table, key in (
        ("stock_deltas", "order_id"),
        ("stock_releases", "order_id"),
        ("stock_adjustments", "adjustment_id"),
        ("merchant_products", "sku_id"),
    ):
        recent.extend(
            tuple(r)
            for r in db.execute(
                f"""SELECT t.created_at,t.{key},t.sku_id FROM {table} t LEFT JOIN merchant_products p ON p.sku_id=t.sku_id WHERE COALESCE(p.store_id,'demo-store')=? ORDER BY t.created_at DESC,t.{key} DESC,t.sku_id DESC LIMIT 100""",
                (store,),
            )
        )
    keys = list(dict.fromkeys([*favorites, *(r[-1] for r in sorted(recent, reverse=True)[:100])]))
    rows = inventory(db, core, keys, store)
    return {
        "items": sorted(rows, key=lambda r: (r["available"], r["sku"])),
        "missing": len(keys) - len(rows),
        "counts": dict(
            db.execute(
                "SELECT status,count(*) FROM orders JOIN seller_orders USING(order_id) WHERE store_id=? AND status IN ('awaiting_payment','processing') GROUP BY status",
                (store,),
            )
        ),
    }


async def snapshot(core, fn, store):
    await core._expire_reservations()

    def read(db):
        db.execute("BEGIN")
        now = to_iso(core.clock())
        due = db.execute(
            """SELECT 1 FROM orders o LEFT JOIN seller_orders s ON s.order_id=o.order_id LEFT JOIN order_reservations r ON r.order_id=o.order_id WHERE COALESCE(s.store_id,'demo-store')=? AND o.status='awaiting_payment' AND COALESCE(julianday(r.expires_at),julianday(o.created_at)+?/86400.0)<=julianday(?) LIMIT 1""",
            (store, core.reservation_ttl_seconds, now),
        ).fetchone()
        return dict(as_of=now, backlog=bool(due), **fn(db))

    return await core.database.read(read)


def history(db, core, p, orders, store):
    where = []
    args = []

    def eq(column, value):
        if value:
            where.append(column + "=?")
            args.append(value)

    if orders:
        status = "CASE WHEN a.status='refunded' THEN 'refunded' ELSE o.status END"
        eq(status, p.status)
        eq("a.status", p.after_sale)
        eq("s.store_id", store)
        eq("s.sub_id", p.order_id)
        if p.fulfillment == "overdue":
            where.append("acceptance_overdue=1")
        elif p.fulfillment:
            where.append(
                status + "='paid' AND COALESCE(a.status,'none') NOT IN ('requested','returning')"
            )
            eq("COALESCE(f.fulfillment,'pending')", p.fulfillment)
        if p.sku:
            where.append(
                "EXISTS (SELECT 1 FROM stock_deltas d LEFT JOIN merchant_products p ON p.sku_id=d.sku_id WHERE d.order_id=o.order_id AND d.sku_id=? AND COALESCE(p.store_id,'demo-store')=s.store_id)"
            )
            args.append(canonical(p.sku))
        args.insert(0, to_iso(core.clock()))
        sql = f"""SELECT {ACCEPTANCE_OVERDUE} acceptance_overdue,COALESCE(a.status,'none') after_sale,a.reason,a.requested_at,a.rejection,a.refunded_at,a.restocked,COALESCE(f.fulfillment,'pending') fulfillment, COALESCE(f.revision,0) revision,
         f.carrier,f.tracking,f.accepted_at,f.shipped_at,f.completed_at,
         s.store_id seller,s.sub_id order_id,o.created_at,o.updated_at,{status} status,s.total_minor,s.lines_json,0 shipping_minor,r.expires_at,
         (SELECT CASE WHEN count(*)>1 THEN 'review' ELSE max(status) END FROM payments WHERE order_id=o.order_id) payment,
         EXISTS(SELECT 1 FROM stock_releases WHERE order_id=o.order_id) released
         FROM seller_orders s JOIN orders o ON s.order_id=o.order_id LEFT JOIN seller_state f ON f.sub_id=s.sub_id LEFT JOIN seller_returns a ON a.sub_id=s.sub_id LEFT JOIN order_reservations r ON r.order_id=o.order_id"""
        order = "o.created_at DESC,o.order_id DESC"
    else:
        eq("COALESCE(p.store_id,'demo-store')", store)
        eq("m.kind", p.kind)
        eq("m.sku_id", canonical(p.sku))
        if p.order_id:
            eq("COALESCE(s.sub_id,ret.sub_id)", p.order_id)
        sql = """SELECT ret.sub_id return_order,m.kind,m.sku_id,m.delta,m.created_at,CASE WHEN m.kind='adjust' THEN m.ref ELSE s.sub_id END ref,a.actor_ref,a.reason,a.before_qty,a.after_qty,a.reverses_id,
         EXISTS(SELECT 1 FROM stock_adjustments b WHERE b.reverses_id=a.adjustment_id) corrected
         FROM stock_movements_v m LEFT JOIN merchant_products p ON p.sku_id=m.sku_id LEFT JOIN seller_orders s ON m.kind!='adjust' AND s.order_id=m.ref AND s.store_id=COALESCE(p.store_id,'demo-store') LEFT JOIN return_stock ret ON m.kind='adjust' AND ret.adjustment_id=m.ref LEFT JOIN stock_adjustments a ON m.kind='adjust' AND m.ref=a.adjustment_id"""
        order = "m.created_at DESC,m.kind DESC,m.ref DESC,m.sku_id DESC"
    if not p.order_id and not (
        orders and (p.after_sale or p.fulfillment or p.status in ("processing", "awaiting_payment"))
    ):
        end = datetime.combine(p.until or core.clock().date(), time(), UTC) + timedelta(days=1)
        where.append(
            ("o" if orders else "m")
            + ".created_at>=? AND "
            + ("o" if orders else "m")
            + ".created_at<?"
        )
        args.extend([to_iso(end - timedelta(days=p.days)), to_iso(end)])
    if where:
        sql += " WHERE " + " AND ".join(where)
    rows = [
        dict(r)
        for r in db.execute(
            sql + " ORDER BY " + order + " LIMIT ? OFFSET ?", [*args, p.limit + 1, p.cursor]
        )
    ]
    if orders:
        for row in rows:
            if row["after_sale"] == "refunded":
                row["payment"] = "refunded"
            raw = row.pop("lines_json")
            row["lines"] = [
                {
                    k: line.get(k)
                    for k in (
                        "sku_id",
                        "name",
                        "attributes",
                        "quantity",
                        "unit_price_minor",
                        "subtotal_minor",
                    )
                }
                for line in json.loads(raw or "[]")
            ]
    return {"items": rows[: p.limit], "cursor": p.cursor + p.limit if len(rows) > p.limit else None}
