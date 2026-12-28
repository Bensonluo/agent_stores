"""Seller transitions run inside the same write transaction as the command receipt."""

import json
from uuid import uuid4

from fastapi import HTTPException

from app.commerce_provider.merchant_queries import inventory

STEPS = {
    "accept": ("pending", "accepted"),
    "ship": ("accepted", "shipped"),
    "complete": ("shipped", "completed"),
}


def snapshot(db, store, sub):
    row = db.execute(
        """SELECT s.*,o.status,COALESCE(f.fulfillment,'pending') fulfillment,
        COALESCE(f.revision,0) revision,COALESCE(r.status,'none') after_sale FROM seller_orders s JOIN orders o USING(order_id)
        LEFT JOIN seller_state f USING(sub_id) LEFT JOIN seller_returns r USING(sub_id) WHERE s.sub_id=? AND s.store_id=?""",
        (sub, store),
    ).fetchone()
    if not row:
        raise HTTPException(404, "NOT_FOUND")
    return row


def record(db, sub, actor, revision, action, now):
    db.execute(
        "INSERT INTO seller_events VALUES (?,?,?,?,?)", (sub, revision + 1, action, actor, now)
    )


def transition(db, core, actor, store, sub, body, now):
    current = snapshot(db, store, sub)
    if current["status"] != "paid" or current["revision"] != body.revision:
        raise HTTPException(409, "ORDER_CHANGED")
    if body.action not in STEPS:
        return resolve(db, core, current, actor, body, now)
    if body.rejection or current["after_sale"] in ("requested", "returning", "refunded"):
        raise HTTPException(409, "RETURN_PENDING")
    before, after = STEPS[body.action]
    if current["fulfillment"] != before:
        raise HTTPException(409, "INVALID_TRANSITION")
    if body.action == "ship":
        if not body.carrier or not body.tracking:
            raise HTTPException(422, "TRACKING_REQUIRED")
    elif body.carrier or body.tracking:
        raise HTTPException(422, "INVALID_TRACKING")
    db.execute("INSERT OR IGNORE INTO seller_state(sub_id) VALUES (?)", (sub,))
    # Timestamp column is selected from the fixed transition table above.
    db.execute(
        f"""UPDATE seller_state SET revision=revision+1,fulfillment=?,{after}_at=?,
        carrier=COALESCE(?,carrier),tracking=COALESCE(?,tracking) WHERE sub_id=?""",
        (after, now, body.carrier, body.tracking, sub),
    )
    record(db, sub, actor, body.revision, body.action, now)
    return {"order_id": sub, "revision": body.revision + 1, "fulfillment": after}


def resolve(db, core, current, actor, body, now):
    sub = current["sub_id"]
    action = body.action
    if body.carrier or body.tracking or (action == "reject") != bool(body.rejection):
        raise HTTPException(422, "INVALID_DECISION")
    required = "requested" if action in ("approve", "reject") else "returning"
    if current["after_sale"] != required:
        raise HTTPException(409, "INVALID_TRANSITION")
    shipped = current["fulfillment"] in ("shipped", "completed")
    status = (
        "rejected"
        if action == "reject"
        else "returning"
        if action == "approve" and shipped
        else "refunded"
    )
    restocked = None
    if status == "refunded":
        restocked = action != "write_off"
        if restocked:
            for line in json.loads(current["lines_json"]):
                sku = line["sku_id"]
                rows = inventory(db, core, [sku], current["store_id"])
                if not rows or rows[0]["anomaly"]:
                    raise HTTPException(409, "INVALID_BALANCE")
                item = rows[0]
                qty = item["available"]
                delta = line["quantity"]
                ref = str(uuid4())
                db.execute(
                    """INSERT INTO stock_adjustments VALUES (?,?,?,'return',?,?,?,?,?,NULL,?)""",
                    (
                        ref,
                        sku,
                        delta,
                        actor,
                        qty,
                        qty + delta,
                        item["version"],
                        item["version"] + 1,
                        now,
                    ),
                )
                db.execute("INSERT INTO return_stock VALUES (?,?,?)", (ref, sub, sku))
    db.execute(
        """UPDATE seller_returns SET status=?,rejection=?,refunded_at=?,restocked=? WHERE sub_id=?""",
        (status, body.rejection, now if status == "refunded" else None, restocked, sub),
    )
    db.execute("UPDATE seller_state SET revision=revision+1 WHERE sub_id=?", (sub,))
    record(db, sub, actor, body.revision, action, now)
    if (
        status == "refunded"
        and not db.execute(
            """SELECT 1 FROM seller_orders s LEFT JOIN seller_returns r USING(sub_id)
        WHERE order_id=? AND COALESCE(r.status,'none')!='refunded' LIMIT 1""",
            (current["order_id"],),
        ).fetchone()
    ):
        for table in ("orders", "payments"):
            if (
                db.execute(
                    f"UPDATE {table} SET status='refunded',updated_at=? WHERE order_id=? AND status='paid'",
                    (now, current["order_id"]),
                ).rowcount
                != 1
            ):
                raise HTTPException(409, "PAYMENT_CHANGED")
    return {
        "order_id": sub,
        "revision": body.revision + 1,
        "after_sale": status,
        "restocked": restocked,
    }
