"""One atomic buyer order and immutable seller-specific fulfillment records."""

import json
from uuid import uuid4

from app.commerce_provider.errors import ProviderRejectedError
from app.models.schemas.storefront import DEFAULT_STORE

# Evaluated against provider time, never the browser clock. Expiry creates an
# option for the buyer, not a scheduled cancellation. Use the same test for
# the merchant queue, buyer progress and the transaction admitting a refund.
ACCEPTANCE_OVERDUE = """(o.status='paid' AND COALESCE(f.fulfillment,'pending')='pending'
    AND COALESCE(a.status,'none') NOT IN ('returning','refunded')
    AND EXISTS (SELECT 1 FROM order_paid_at paid WHERE paid.order_id=o.order_id
        AND paid.estimated=0 AND julianday(paid.paid_at)+1<=julianday(?)))"""


def upgrade(db):
    # Previous local builds enforced demo-store via an inline SQLite check.
    db.execute("BEGIN IMMEDIATE")
    try:
        sql = db.execute("SELECT sql FROM sqlite_master WHERE name='merchant_products'").fetchone()[
            0
        ]
        if "CHECK(store_id='demo-store')" in sql:
            db.execute("ALTER TABLE merchant_products RENAME TO old_single_store_products")
            db.execute(sql.replace("CHECK(store_id='demo-store')", ""))
            db.execute("INSERT INTO merchant_products SELECT * FROM old_single_store_products")
            db.execute("DROP TABLE old_single_store_products")
        db.execute(
            "CREATE INDEX IF NOT EXISTS products_store ON merchant_products(store_id,listed)"
        )
        db.execute("""CREATE TABLE IF NOT EXISTS seller_orders(
            sub_id TEXT PRIMARY KEY,order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
            store_id TEXT NOT NULL, total_minor INTEGER NOT NULL,lines_json TEXT NOT NULL,
            UNIQUE(order_id,store_id))""")
        db.execute(
            "CREATE INDEX IF NOT EXISTS seller_orders_store ON seller_orders(store_id,order_id)"
        )
        db.execute("""INSERT INTO seller_orders(sub_id,order_id,store_id,total_minor,lines_json)
            SELECT o.order_id,o.order_id,'demo-store',o.total_minor,COALESCE(q.lines_json,'[]') FROM orders o
            LEFT JOIN quotes q ON q.quote_id=o.quote_id
            WHERE NOT EXISTS(SELECT 1 FROM seller_orders s WHERE s.order_id=o.order_id)
            AND NOT EXISTS(SELECT 1 FROM quote_sellers qs WHERE qs.quote_id=o.quote_id AND qs.store_id!='demo-store')""")
        db.execute("""CREATE TABLE IF NOT EXISTS seller_state(
            sub_id TEXT PRIMARY KEY REFERENCES seller_orders(sub_id) ON DELETE CASCADE,
            revision INTEGER NOT NULL DEFAULT 0, fulfillment TEXT NOT NULL DEFAULT 'pending',
            carrier TEXT, tracking TEXT, accepted_at TEXT, shipped_at TEXT, completed_at TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS seller_events(
            sub_id TEXT NOT NULL REFERENCES seller_orders(sub_id) ON DELETE CASCADE,
            revision INTEGER NOT NULL, action TEXT NOT NULL, actor TEXT NOT NULL,
            created_at TEXT NOT NULL, PRIMARY KEY(sub_id,revision))""")
        db.execute("""CREATE TABLE IF NOT EXISTS seller_returns(
            sub_id TEXT PRIMARY KEY REFERENCES seller_orders(sub_id) ON DELETE CASCADE,
            status TEXT NOT NULL, reason TEXT NOT NULL, request_revision INTEGER NOT NULL,
            requested_at TEXT NOT NULL, rejection TEXT, refunded_at TEXT, restocked INTEGER)""")
        db.execute("""CREATE TABLE IF NOT EXISTS return_stock(
            adjustment_id TEXT PRIMARY KEY REFERENCES stock_adjustments(adjustment_id),
            sub_id TEXT NOT NULL REFERENCES seller_orders(sub_id), sku_id TEXT NOT NULL,
            UNIQUE(sub_id,sku_id))""")
        # Keep the original settlement date even if a later refund changes updated_at.
        db.execute("""CREATE TABLE IF NOT EXISTS order_paid_at(
            order_id TEXT PRIMARY KEY REFERENCES orders(order_id) ON DELETE CASCADE,
            paid_at TEXT NOT NULL, estimated INTEGER NOT NULL DEFAULT 0)""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS order_payment_date AFTER UPDATE OF status ON orders
            WHEN NEW.status='paid' BEGIN INSERT OR IGNORE INTO order_paid_at(order_id,paid_at)
            VALUES (NEW.order_id, NEW.updated_at); END""")
        db.execute("""INSERT OR IGNORE INTO order_paid_at(order_id,paid_at,estimated)
            SELECT order_id,CASE WHEN status='paid' THEN updated_at ELSE created_at END,status='refunded'
            FROM orders WHERE status IN ('paid','refunded')""")
        db.execute("CREATE INDEX IF NOT EXISTS by_paid_date ON order_paid_at(paid_at)")
        db.execute("COMMIT")
    except Exception:
        db.rollback()
        raise


def split(db, quote_id, order_id, lines):
    sellers = {
        r["sku_id"]: r
        for r in db.execute(
            """SELECT s.*,p.store_id AS current_store,p.revision AS current_revision
        FROM quote_sellers s LEFT JOIN merchant_products p ON p.sku_id=s.sku_id WHERE s.quote_id=?""",
            (quote_id,),
        )
    }
    groups = {}
    for line in lines:
        sku = line["sku_id"]
        seller = sellers.get(sku)
        if sku.startswith("SKU-M") and (
            not seller
            or seller["store_id"] != seller["current_store"]
            or seller["revision"] != seller["current_revision"]
        ):
            raise ProviderRejectedError("商品已变化，请重新报价")
        store = seller["store_id"] if seller else DEFAULT_STORE
        groups.setdefault(store, []).append(line)
    for store, own in groups.items():
        sub = order_id if len(groups) == 1 else "so_" + uuid4().hex
        db.execute(
            "INSERT INTO seller_orders VALUES (?,?,?,?,?)",
            (
                sub,
                order_id,
                store,
                sum(x["subtotal_minor"] for x in own),
                json.dumps(own, ensure_ascii=False),
            ),
        )


def breakdown(db, order_id, now):
    return [
        dict(row)
        for row in db.execute(
            f"""SELECT s.store_id,s.sub_id,s.total_minor,COALESCE(f.revision,0) revision,
            COALESCE(f.fulfillment,'pending') fulfillment,f.carrier,f.tracking,
            COALESCE(a.status,'none') after_sale,a.rejection,
            {ACCEPTANCE_OVERDUE} acceptance_overdue,
            CASE WHEN a.reason IN ('seller_cannot_deliver','seller_out_of_stock','seller_other')
                THEN substr(a.reason,8) WHEN a.reason='acceptance_timeout' THEN a.reason END cancel_reason
            FROM seller_orders s JOIN orders o USING(order_id) LEFT JOIN seller_state f USING(sub_id)
            LEFT JOIN seller_returns a USING(sub_id) WHERE s.order_id=? ORDER BY store_id""",
            (now, order_id),
        )
    ]


async def request_return(core, owner, order_id, body):
    from app.commerce_provider.core import to_iso

    def work(db):
        now = to_iso(core.clock())
        row = db.execute(
            f"""SELECT s.*,o.status,COALESCE(f.revision,0) revision,COALESCE(a.status,'none') after_sale,
            a.request_revision,a.reason, COALESCE(f.fulfillment,'pending') fulfillment,
            {ACCEPTANCE_OVERDUE} acceptance_overdue FROM seller_orders s JOIN orders o USING(order_id)
            LEFT JOIN seller_state f USING(sub_id) LEFT JOIN seller_returns a USING(sub_id)
            WHERE o.owner_user_id=? AND s.order_id=? AND s.sub_id=?""",
            (now, owner, order_id, body.sub_id),
        ).fetchone()
        if not row:
            raise ProviderRejectedError("订单不可用")
        if row["request_revision"] == body.revision and row["reason"] == body.reason:
            return
        if row["status"] != "paid" or row["revision"] != body.revision:
            raise ProviderRejectedError("请刷新订单并核对售后进度")
        if body.reason == "acceptance_timeout":
            if not row["acceptance_overdue"]:
                raise ProviderRejectedError("该店铺订单未超出接单时限")
            from app.commerce_provider.fulfillment import cancel_unshipped

            cancel_unshipped(db, core, row, "buyer", body.reason, now)
            return
        if row["after_sale"] not in ("none", "rejected"):
            raise ProviderRejectedError("请刷新订单并核对售后进度")
        db.execute(
            """INSERT INTO seller_returns(sub_id,status,reason,request_revision,requested_at)
            VALUES (?,'requested',?,?,?) ON CONFLICT(sub_id) DO UPDATE SET status='requested',
            reason=excluded.reason,request_revision=excluded.request_revision,
            requested_at=excluded.requested_at,rejection=NULL""",
            (body.sub_id, body.reason, body.revision, now),
        )
        db.execute(
            """INSERT INTO seller_state(sub_id,revision) VALUES (?,1)
            ON CONFLICT(sub_id) DO UPDATE SET revision=revision+1""",
            (body.sub_id,),
        )
        db.execute(
            "INSERT INTO seller_events VALUES (?,?,?,?,?)",
            (body.sub_id, body.revision + 1, "request", "buyer", now),
        )

    await core.database.write(work)
    return await core.get_order(owner, order_id)
