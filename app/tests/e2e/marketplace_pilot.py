"""Local independent-store acceptance, launched by merchant_smoke --pilot."""

import asyncio
import os
from pathlib import Path

from app.commerce_provider.merchant_queries import inventory
from app.tests.e2e.purpose_eval import CASES, script


def verify(db, core, *, mixed=False):
    for table in ("orders", "payments"):
        assert [tuple(row) for row in db.execute(f"SELECT status,total_minor FROM {table}")] == [
            ("refunded", 28800)
        ]
    orders = db.execute(
        """SELECT s.store_id,s.total_minor,f.fulfillment,r.status,r.reason,r.restocked
        FROM seller_orders s JOIN seller_state f USING(sub_id)
        JOIN seller_returns r USING(sub_id) ORDER BY store_id"""
    ).fetchall()
    assert [r["store_id"] for r in orders] == ["audio-lab", "vision-lab"]
    assert [r["total_minor"] for r in orders] == [9900, 18900]
    assert all(r["status"] == "refunded" and r["restocked"] for r in orders)
    assert orders[0]["reason"] == "seller_out_of_stock" and orders[1]["fulfillment"] == "completed"
    assert db.execute("SELECT count(*) FROM return_stock").fetchone()[0] == 2
    inventory_by_store = {}
    for store, sku in db.execute("SELECT store_id,sku_id FROM merchant_products"):
        (row,) = inventory(db, core, [sku], store)
        assert row["initial"] == row["available"] == 3
        assert row["held"] == row["processing"] == 0 and not row["anomaly"]
        inventory_by_store[store] = row["listed"]
    expected = {"audio-lab": False, "vision-lab": True}
    if mixed:
        expected["studio-lab"] = True
    assert inventory_by_store == expected
    return {r["store_id"]: r["total_minor"] for r in orders}


async def run_pilot(front, password, llm, core, *, live, mixed=False):
    if not live:
        llm.plans = [
            *(script(CASES["meeting"]) for _ in range(4 if mixed else 1)),
            {"tool": "list_recent_orders", "arguments": {}},
            None,
        ]
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "TMPDIR",
            "NODE_PATH",
            "PLAYWRIGHT_BROWSERS_PATH",
            "MERCHANT_SHOTS",
        )
        if k in os.environ
    }
    proc = await asyncio.create_subprocess_exec(
        "node",
        str(Path(__file__).with_suffix(".cjs")),
        front,
        "mixed" if mixed else "merchant",
        env={**env, "SMOKE_PASS": password},
    )
    try:
        result = await asyncio.wait_for(proc.wait(), timeout=360)
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()
    if result:
        raise RuntimeError("Pilot browser did not complete")
    if live:
        assert llm.tools["commerce_suggest_setup"] > 0
        print("Real model calls", llm.calls, dict(llm.tools))
    totals = await core.database.read(lambda db: verify(db, core, mixed=mixed))
    print(
        "PASS refunded totals (minor units)", totals, "stock restored, unavailable listing paused"
    )
