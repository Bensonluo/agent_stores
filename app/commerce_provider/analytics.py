"""Visitor/SKU attribution. Only anonymous aggregates leave the commerce provider."""

from datetime import UTC, timedelta

from app.commerce_provider.errors import ProviderNotFoundError
from app.commerce_provider.inventory import product

SCHEMA = """
CREATE TABLE IF NOT EXISTS product_views (
  store_id TEXT NOT NULL, owner INTEGER NOT NULL, sku TEXT NOT NULL, name TEXT NOT NULL,
  source TEXT NOT NULL CHECK(source IN ('search','shelf')), seen TEXT NOT NULL,
  day TEXT NOT NULL, PRIMARY KEY(store_id,day,owner,sku,source)
);
CREATE INDEX IF NOT EXISTS views_sku ON product_views(store_id,sku,seen);
CREATE INDEX IF NOT EXISTS views_period ON product_views(store_id,seen);
CREATE INDEX IF NOT EXISTS views_retention ON product_views(seen);
CREATE TABLE IF NOT EXISTS product_adds (
  store_id TEXT NOT NULL, owner INTEGER NOT NULL, sku TEXT NOT NULL, name TEXT NOT NULL,
  cart_id TEXT NOT NULL, version INTEGER NOT NULL, units INTEGER NOT NULL CHECK(units>0),
  added TEXT NOT NULL, PRIMARY KEY(cart_id,version,sku)
);
CREATE INDEX IF NOT EXISTS adds_period ON product_adds(store_id,added);
CREATE INDEX IF NOT EXISTS adds_retention ON product_adds(added);
"""


def _store(item):
    return item.attributes["商户"] if item.sku_id.startswith("SKU-M") else "demo-store"


def record_views(db, catalog, owner, skus, source, moment):
    now = moment.astimezone(UTC).isoformat()
    for sku in dict.fromkeys(skus):
        try:
            item = product(db, catalog, sku)
        except ProviderNotFoundError:
            continue  # Delisted between rendering the card and visibility.
        db.execute(
            """INSERT INTO product_views(store_id,owner,sku,name,source,seen,day)
               VALUES(?,?,?,?,?,?,?) ON CONFLICT(store_id,day,owner,sku,source) DO NOTHING""",
            (_store(item), owner, sku, item.name, source, now, now[:10]),
        )
    prune(db, moment)


def prune(db, moment):
    # Incremental cleanup only; never touch ledger or stock tables.
    cutoff = (moment.astimezone(UTC) - timedelta(days=32)).isoformat()
    for table, column in (("product_views", "seen"), ("product_adds", "added")):
        db.execute(
            f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE {column}<? ORDER BY {column} LIMIT 128)",
            (cutoff,),
        )


def record_adds(db, owner, cart, version, lines, moment):
    """Called inside the idempotent cart write, before replacing its current lines."""
    previous = dict(db.execute("SELECT sku_id,quantity FROM cart_lines WHERE cart_id=?", (cart,)))
    for item in lines:
        delta = item.quantity - previous.get(item.sku_id, 0)
        if delta > 0:
            db.execute(
                """INSERT INTO product_adds(store_id,owner,sku,name,cart_id,version,units,added)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (
                    _store(item),
                    owner,
                    item.sku_id,
                    item.name,
                    cart,
                    version,
                    delta,
                    moment.astimezone(UTC).isoformat(),
                ),
            )
    prune(db, moment)


# Only link a paid line to an exposure through an addition of that SKU on the
# actual checked-out cart. Independent totals include direct and legacy sales.
FUNNEL = """
WITH seen AS (
 SELECT owner,sku,max(name) name,min(seen) first_seen,count(*) views,
        sum(source='search') searches,sum(source='shelf') shelf
 FROM product_views WHERE store_id=:store AND seen>=:start AND seen<:end
 GROUP BY owner,sku
), adds AS (
 SELECT owner,sku,name,cart_id,units,added
 FROM product_adds WHERE store_id=:store AND added>=:start AND added<:end
), paid AS (
 SELECT o.owner_user_id owner,json_extract(j.value,'$.sku_id') sku,
        json_extract(j.value,'$.name') name,q.cart_id,p.paid_at,p.estimated
 FROM seller_orders s JOIN order_paid_at p USING(order_id)
 JOIN orders o USING(order_id) JOIN quotes q ON q.quote_id=o.quote_id,
 json_each(s.lines_json) j
 WHERE s.store_id=:store AND p.paid_at>=:start AND p.paid_at<:end
), events AS (
 SELECT owner,sku,name,views,searches,shelf,0 units,0 buyer,0 reached_cart,0 converted FROM seen
 UNION ALL
 SELECT a.owner,a.sku,a.name,0,0,0,a.units,0,
        v.first_seen IS NOT NULL, p.cart_id IS NOT NULL
 FROM adds a LEFT JOIN seen v ON v.owner=a.owner AND v.sku=a.sku AND v.first_seen<=a.added
 LEFT JOIN paid p ON v.first_seen IS NOT NULL AND p.owner=a.owner AND p.sku=a.sku
                   AND p.cart_id=a.cart_id AND p.paid_at>=a.added AND p.estimated=0
 UNION ALL
 SELECT owner,sku,name,0,0,0,0,1,0,0 FROM paid
), per_product AS (
 SELECT owner,sku,max(name) name,sum(views) views,sum(searches) searches,sum(shelf) shelf,
        sum(units) units,max(buyer) buyer,max(reached_cart) reached_cart,max(converted) converted
 FROM events GROUP BY owner,sku
), grouped AS (
 SELECT * FROM per_product
 UNION ALL
 SELECT owner,NULL,NULL,sum(views),sum(searches),sum(shelf),sum(units),max(buyer),
        max(reached_cart),max(converted) FROM per_product GROUP BY owner
)
SELECT sku,max(name) name,sum(views) views,sum(searches) searches,sum(shelf) shelf,
       sum(views>0) visitors,sum(units>0) cart_visitors,sum(units) cart_units,sum(buyer) buyers,
       sum(reached_cart) reached_cart,sum(converted) converted
FROM grouped GROUP BY sku
ORDER BY sku IS NULL DESC,views DESC,cart_visitors DESC,buyers DESC,sku LIMIT 11
"""


def funnel(db, window):
    store, start, end = window
    rows = [dict(r) for r in db.execute(FUNNEL, {"store": store, "start": start, "end": end})]
    if not rows:
        return {
            "views": 0,
            "searches": 0,
            "shelf": 0,
            "visitors": 0,
            "cart_visitors": 0,
            "cart_units": 0,
            "buyers": 0,
            "reached_cart": 0,
            "converted": 0,
            "products": [],
        }
    total, *products = rows
    del total["sku"], total["name"]
    return dict(**total, products=products)
