"""Seller transitions run inside the same write transaction as the command receipt."""

import json
from uuid import uuid4

from fastapi import HTTPException

from app.commerce_provider.errors import ProviderConflictError, ProviderRejectedError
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
    if body.action == "cancel":
        if not body.cancel_reason or body.carrier or body.tracking or body.rejection:
            raise HTTPException(422, "INVALID_CANCELLATION")
        if current["fulfillment"] not in ("pending", "accepted") or current["after_sale"] not in (
            "none",
            "rejected",
        ):
            raise HTTPException(409, "ORDER_CHANGED")
        unavailable = None
        if body.cancel_reason == "out_of_stock":
            # Do not sell the released units until the operator checks this listing.
            skus = [line["sku_id"] for line in json.loads(current["lines_json"])]
            unavailable = body.unavailable_sku or (skus[0] if len(skus) == 1 else None)
            if unavailable not in skus or not unavailable.startswith("SKU-M"):
                raise HTTPException(422, "LISTING_REQUIRED")
            from app.commerce_provider.merchant_commands import expire_quotes

            if (
                db.execute(
                    "UPDATE merchant_products SET listed=0,revision=revision+1 WHERE store_id=? AND sku_id=?",
                    (store, unavailable),
                ).rowcount
                != 1
            ):
                raise HTTPException(409, "ORDER_CHANGED")
            expire_quotes(db, now, unavailable)
        elif body.unavailable_sku:
            raise HTTPException(422, "INVALID_CANCELLATION")
        result = cancel_unshipped(db, core, current, actor, "seller_" + body.cancel_reason, now)
        if unavailable:
            result["suspended_sku"] = unavailable
        return result
    if body.cancel_reason or body.unavailable_sku:
        raise HTTPException(422, "INVALID_CANCELLATION")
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
    if status == "refunded":
        return refund_seller(db, core, current, actor, action, now, restock=action != "write_off")
    db.execute(
        "UPDATE seller_returns SET status=?,rejection=? WHERE sub_id=?",
        (status, body.rejection, sub),
    )
    db.execute("UPDATE seller_state SET revision=revision+1 WHERE sub_id=?", (sub,))
    record(db, sub, actor, body.revision, action, now)
    return {"order_id": sub, "revision": body.revision + 1, "after_sale": status, "restocked": None}


def cancel_unshipped(db, core, current, actor, reason, now):
    """Shared by the buyer's full refund, an overdue store and merchant cancellations."""
    if (
        current["status"] != "paid"
        or current["fulfillment"] not in ("pending", "accepted")
        or current["after_sale"] in ("returning", "refunded")
        or (current["after_sale"] == "requested" and reason != "acceptance_timeout")
    ):
        raise ProviderRejectedError("请在购买状态中按店铺处理售后")
    sub = current["sub_id"]
    db.execute("INSERT OR IGNORE INTO seller_state(sub_id) VALUES (?)", (sub,))
    db.execute(
        """INSERT INTO seller_returns(sub_id,status,reason,request_revision,requested_at)
        VALUES (?,'requested',?,?,?) ON CONFLICT(sub_id) DO UPDATE SET status='requested',
        reason=excluded.reason,request_revision=excluded.request_revision,requested_at=excluded.requested_at,rejection=NULL""",
        (sub, reason, current["revision"], now),
    )
    return refund_seller(db, core, current, actor, reason, now, restock=True)


def refund_seller(db, core, current, actor, action, now, *, restock):
    """A single seller refund, inventory posting and payment finalization in one write."""
    sub = current["sub_id"]
    if restock:
        for line in json.loads(current["lines_json"]):
            sku = line["sku_id"]
            rows = inventory(db, core, [sku], current["store_id"])
            if not rows or rows[0]["anomaly"]:
                raise ProviderConflictError("请先核对库存余额")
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
        """UPDATE seller_returns SET status='refunded',rejection=NULL,refunded_at=?,restocked=? WHERE sub_id=?""",
        (now, restock, sub),
    )
    db.execute("UPDATE seller_state SET revision=revision+1 WHERE sub_id=?", (sub,))
    record(db, sub, actor, current["revision"], action, now)
    if not db.execute(
        """SELECT 1 FROM seller_orders s LEFT JOIN seller_returns r USING(sub_id)
        WHERE order_id=? AND COALESCE(r.status,'none')!='refunded' LIMIT 1""",
        (current["order_id"],),
    ).fetchone():
        for table in ("orders", "payments"):
            if (
                db.execute(
                    f"UPDATE {table} SET status='refunded',updated_at=? WHERE order_id=? AND status='paid'",
                    (now, current["order_id"]),
                ).rowcount
                != 1
            ):
                raise ProviderConflictError("付款状态已变化，请刷新订单")
    return {
        "order_id": sub,
        "revision": current["revision"] + 1,
        "after_sale": "refunded",
        "restocked": restock,
    }


def refund_unshipped_order(db, core, order_id, now):
    # The caller checks replay before this point. No startup sweep of historical refunds.
    sellers = db.execute(
        "SELECT store_id,sub_id FROM seller_orders WHERE order_id=? ORDER BY store_id",
        (order_id,),
    ).fetchall()
    if not sellers:
        raise ProviderRejectedError("请先核对订单店铺")
    for row in sellers:
        current = snapshot(db, row["store_id"], row["sub_id"])
        cancel_unshipped(db, core, current, "buyer", "full_refund", now)
