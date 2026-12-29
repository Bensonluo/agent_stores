"""Store-scoped sales, return flows and current operational queues."""

from datetime import UTC, datetime, time, timedelta

from app.commerce_provider.analytics import funnel
from app.commerce_provider.core import to_iso
from app.commerce_provider.merchant_queries import focus, inventory
from app.commerce_provider.sellers import ACCEPTANCE_OVERDUE


def order_tasks(db, core, store):
    """Current shop queues, independent of the sales window and favorite products."""
    tasks = dict(
        db.execute(
            """SELECT CASE WHEN r.status IN ('requested','returning') THEN r.status
        ELSE COALESCE(f.fulfillment,'pending') END task,count(*)
        FROM seller_orders s JOIN orders o USING(order_id) LEFT JOIN seller_state f USING(sub_id)
        LEFT JOIN seller_returns r USING(sub_id)
        WHERE s.store_id=? AND o.status='paid' AND COALESCE(r.status,'none')!='refunded'
        GROUP BY task""",
            (store,),
        )
    )
    overdue = db.execute(
        f"""SELECT count(*) FROM seller_orders s JOIN orders o USING(order_id)
        LEFT JOIN seller_state f USING(sub_id) LEFT JOIN seller_returns a USING(sub_id)
        WHERE s.store_id=? AND {ACCEPTANCE_OVERDUE}""",
        (store, to_iso(core.clock())),
    ).fetchone()[0]
    return {"tasks": tasks, "overdue": overdue}


def dashboard(db, core, store, days, favorites):
    today = core.clock().astimezone(UTC).date()
    start = datetime.combine(today - timedelta(days=days - 1), time(), UTC)
    window = (store, to_iso(start), to_iso(start + timedelta(days=days)))
    daily = {}
    for index in range(days):
        date = (start.date() + timedelta(days=index)).isoformat()
        daily[date] = {
            "date": date,
            "gross": 0,
            "orders": 0,
            "units": 0,
            "refunds": 0,
            "refund_orders": 0,
            "estimated": 0,
        }
    sales = """FROM seller_orders s JOIN order_paid_at p USING(order_id)
        WHERE s.store_id=? AND p.paid_at>=? AND p.paid_at<?"""
    for row in db.execute(
        """SELECT substr(p.paid_at,1,10) day,sum(s.total_minor) gross,
        count(*) orders,sum(p.estimated) estimated,
        sum((SELECT sum(json_extract(value,'$.quantity')) FROM json_each(s.lines_json))) units
        """
        + sales
        + " GROUP BY day",
        window,
    ):
        daily[row["day"]].update(
            gross=row["gross"],
            orders=row["orders"],
            units=row["units"] or 0,
            estimated=row["estimated"],
        )
    # Refund each seller once, even when the last return also closes the parent.
    for row in db.execute(
        """WITH refunds AS (
        SELECT s.total_minor, COALESCE(r.refunded_at,CASE WHEN o.status='refunded' THEN o.updated_at END) moment
        FROM seller_orders s JOIN orders o USING(order_id) LEFT JOIN seller_returns r USING(sub_id)
        WHERE s.store_id=?)
        SELECT substr(moment,1,10) day,sum(total_minor) amount,count(*) n FROM refunds
        WHERE moment>=? AND moment<? GROUP BY day""",
        window,
    ):
        daily[row["day"]].update(refunds=row["amount"], refund_orders=row["n"])
    totals = {
        k: sum(d[k] for d in daily.values())
        for k in ("gross", "orders", "units", "refunds", "refund_orders", "estimated")
    }
    totals["net"] = totals["gross"] - totals["refunds"]
    top = [
        dict(r)
        for r in db.execute(
            """SELECT json_extract(j.value,'$.sku_id') sku,
        json_extract(j.value,'$.name') name,sum(json_extract(j.value,'$.quantity')) units,
        sum(json_extract(j.value,'$.subtotal_minor')) gross,max(p.paid_at) last_sale
        FROM seller_orders s JOIN order_paid_at p USING(order_id),json_each(s.lines_json) j
        WHERE s.store_id=? AND p.paid_at>=? AND p.paid_at<?
        GROUP BY sku ORDER BY units DESC,gross DESC,sku LIMIT 10""",
            window,
        )
    ]
    keys = [
        r[0]
        for r in db.execute(
            "SELECT sku_id FROM merchant_products WHERE store_id=? AND listed=1 ORDER BY sku_id LIMIT 1000",
            (store,),
        )
    ]
    if store == "demo-store":
        keys.extend(
            i["sku"]
            for i in focus(db, core, favorites, store)["items"]
            if i["origin"] == "generated"
        )
    alerts = []
    for i in range(0, len(keys), 400):
        alerts.extend(
            {k: item[k] for k in ("sku", "name", "available")}
            for item in inventory(db, core, keys[i : i + 400], store)
            if item["available"] <= 5
        )
    alerts.sort(key=lambda a: (a["available"], a["sku"]))
    # Only this shop's own listed products can be diagnosed as unseen.
    unseen = [
        dict(r)
        for r in db.execute(
            """SELECT sku_id sku,name FROM merchant_products m
           WHERE store_id=? AND listed=1 AND NOT EXISTS (
             SELECT 1 FROM product_views v WHERE v.store_id=m.store_id
             AND v.sku=m.sku_id AND v.seen>=? AND v.seen<?)
           ORDER BY created_at DESC,sku_id LIMIT 5""",
            window,
        )
    ]
    # Count historical activity independently of exposure attribution. Current
    # stock is a snapshot; cumulative adds are not outstanding orders.
    demand = [
        dict(r)
        for r in db.execute(
            """SELECT a.sku, count(DISTINCT a.owner) shoppers, sum(a.units) added_units
           FROM product_adds a WHERE a.store_id=? AND a.added>=? AND a.added<?
           GROUP BY a.sku ORDER BY shoppers DESC,added_units DESC,a.sku LIMIT 10""",
            window,
        )
    ]
    now = {
        i["sku"]: i for i in inventory(db, core, [r["sku"] for r in demand], store) if i["listed"]
    }
    supply = [
        {**r, "available": now[r["sku"]]["available"], "name": now[r["sku"]]["name"]}
        for r in demand
        if r["sku"] in now
    ]
    return {
        "supply": supply,
        "unseen": unseen,
        "funnel": funnel(db, window),
        "totals": totals,
        "daily": list(daily.values()),
        "top": top,
        **order_tasks(db, core, store),
        "checked": len(keys),
        "alerts": alerts[:10],
        "low": len(alerts),
        "empty": sum(a["available"] == 0 for a in alerts),
    }
