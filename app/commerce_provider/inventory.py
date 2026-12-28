"""Inventory shared by catalog reads and order transactions."""

import json

from app.commerce_provider.errors import ProviderNotFoundError, ProviderRejectedError
from app.models.schemas.commerce import CatalogItem

SCHEMA = """
CREATE TABLE IF NOT EXISTS merchant_products(
 sku_id TEXT PRIMARY KEY, store_id TEXT NOT NULL,
 name TEXT NOT NULL, category_id TEXT NOT NULL, attributes TEXT NOT NULL,
 price INTEGER NOT NULL CHECK(price>0),initial INTEGER NOT NULL CHECK(initial>=0),
 cap INTEGER NOT NULL CHECK(cap>0), listed INTEGER NOT NULL DEFAULT 0,
 revision INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stock_adjustments(
 adjustment_id TEXT PRIMARY KEY,sku_id TEXT NOT NULL,delta INTEGER NOT NULL CHECK(delta<>0),
 reason TEXT NOT NULL,actor_ref TEXT NOT NULL,before_qty INTEGER NOT NULL CHECK(before_qty>=0),
 after_qty INTEGER NOT NULL CHECK(after_qty>=0 AND after_qty=before_qty+delta),
 version_before INTEGER NOT NULL,version_after INTEGER NOT NULL,
 reverses_id TEXT UNIQUE REFERENCES stock_adjustments(adjustment_id),created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stock_versions(sku_id TEXT PRIMARY KEY,version INTEGER NOT NULL);
CREATE VIEW IF NOT EXISTS stock_movements_v AS
 SELECT sku_id,delta,order_id AS ref,created_at,'reserve' AS kind FROM stock_deltas
 UNION ALL SELECT sku_id,delta,order_id,created_at,'release' FROM stock_releases
 UNION ALL SELECT sku_id,delta,adjustment_id,created_at,'adjust' FROM stock_adjustments;
CREATE INDEX IF NOT EXISTS deltas_order ON stock_deltas(order_id);
CREATE INDEX IF NOT EXISTS orders_recent ON orders(created_at,order_id);
CREATE INDEX IF NOT EXISTS adjustments_sku ON stock_adjustments(sku_id,created_at);
CREATE TRIGGER IF NOT EXISTS adjustment_generation AFTER INSERT ON stock_adjustments BEGIN
 UPDATE stock_generation SET generation=generation+1 WHERE singleton=1;
END;
"""
for table, key in (
    ("stock_deltas", "order_id"),
    ("stock_releases", "order_id"),
    ("stock_adjustments", "adjustment_id"),
):
    SCHEMA += f"CREATE INDEX IF NOT EXISTS {table}_recent ON {table}(created_at,{key},sku_id);"
    for event in ["INSERT"] if table == "stock_adjustments" else ["INSERT", "UPDATE", "DELETE"]:
        ref = "OLD" if event == "DELETE" else "NEW"
        extra = (
            "UPDATE stock_versions SET version=version+1 WHERE sku_id=OLD.sku_id AND OLD.sku_id<>NEW.sku_id;"
            if event == "UPDATE"
            else ""
        )
        SCHEMA += f"""CREATE TRIGGER IF NOT EXISTS {table}_{event}_version AFTER {event} ON {table} BEGIN
        INSERT INTO stock_versions VALUES({ref}.sku_id,1) ON CONFLICT(sku_id) DO UPDATE SET version=version+1;
        {extra} END;"""


def canonical(sku: str) -> str:
    return sku.strip().upper()


def product(db, catalog, sku, delta=0, *, include_hidden=False) -> CatalogItem:
    if sku.startswith("SKU-M"):
        row = db.execute("SELECT * FROM merchant_products WHERE sku_id=?", (sku,)).fetchone()
        if row and (row["listed"] or include_hidden):
            return merchant_item(row, delta)
    else:
        n = catalog.parse_sku_id(sku)
        if n is not None:
            try:
                return catalog.materialize(n, delta)
            except ProviderRejectedError:
                pass
    raise ProviderNotFoundError("商品不存在或已下架")


def merchant_item(row, delta):
    attrs = json.loads(row["attributes"])
    return CatalogItem(
        product_id="PRD-" + row["sku_id"][4:],
        sku_id=row["sku_id"],
        category_id=row["category_id"],
        name=row["name"],
        description=row["name"],
        attributes={**attrs, "商户": row["store_id"]},
        unit_price_minor=row["price"],
        available_quantity=max(0, row["initial"] + delta),
        max_order_quantity=row["cap"],
    )


SCHEMA += """
CREATE TABLE IF NOT EXISTS merchant_receipts(
 actor_ref TEXT NOT NULL,request_key TEXT NOT NULL,digest TEXT NOT NULL,
 result TEXT NOT NULL,created_at TEXT NOT NULL,PRIMARY KEY(actor_ref,request_key));
CREATE TABLE IF NOT EXISTS quote_sellers(
 quote_id TEXT NOT NULL REFERENCES quotes(quote_id),sku_id TEXT NOT NULL,
 store_id TEXT NOT NULL,revision INTEGER NOT NULL,PRIMARY KEY(quote_id,sku_id));
CREATE INDEX IF NOT EXISTS quote_sellers_sku ON quote_sellers(sku_id);
"""


def eligible(rows, catalog, query, filters, deltas):
    if not rows:
        return []
    categories = {c.category_id: c for c in catalog.registry_taxonomy().categories}
    words = catalog._tokenize(query)
    out = []
    for row in rows:
        if filters.store_id is not None and filters.store_id != row["store_id"]:
            continue
        cat = categories.get(row["category_id"])
        if not cat:
            continue
        item = merchant_item(row, deltas.get(row["sku_id"], 0))
        if filters.in_stock and item.available_quantity <= 0:
            continue
        if filters.min_price_minor is not None and item.unit_price_minor < filters.min_price_minor:
            continue
        if filters.max_price_minor is not None and item.unit_price_minor > filters.max_price_minor:
            continue
        if any(item.attributes.get(k) not in v for k, v in filters.attributes.items() if v):
            continue
        blob = " ".join(
            [
                item.name,
                item.sku_id,
                cat.name,
                cat.category_id,
                *cat.provider_aliases,
                *item.attributes.values(),
            ]
        ).casefold()
        if all(w in blob for w in words):
            out.append(item)
    return out
