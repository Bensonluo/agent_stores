"""Replay a real guest purchase across stock loss, expired quotes and duplicate clicks.

The model must find the requested merchant offer. Everything after discovery is
an explicit buyer action against a disposable local ASGI store. Never use a
pre-existing order, guest or database. Only --live enables model traffic.
"""

import argparse
import asyncio
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from sqlalchemy import select

from app.models.database.message import Message
from app.tests.e2e.shopping_eval import OFFERS, SEARCH, model_usage, store
from app.tests.evaluation.test_guest_commerce_flow import _BROWSER, _scope

CASES = {
    "tx_stock_change": "报价后售罄，旧报价不得下单；补货后重新确认",
    "tx_quote_expired": "报价过期，重新结算并确认新报价",
    "tx_double_click": "重复点击同一张订单卡和支付卡，均只执行一次",
}
PRODUCT = OFFERS[8]
SKU, NAME, PRICE = PRODUCT[0], PRODUCT[2], PRODUCT[5]
QUERY = f"帮我查一下{NAME}的价格和库存，先不要加购。"
FIELDS = (
    "action",
    "purchase_id",
    "purchase_version",
    "generation",
    "quote_hash",
    "total_minor",
    "currency",
)
TOOLS = (
    SEARCH,
    "commerce_add_bundle",
    "commerce_prepare_checkout",
    "commerce_commit_checkout",
    "commerce_mock_pay",
)


def ledger(db):
    """Read authoritative facts, omitting buyer, quote, order and payment identifiers."""
    return dict(
        db.execute(
            """SELECT
        (SELECT COUNT(*) FROM cart_lines) AS lines,
        (SELECT COUNT(*) FROM cart_lines WHERE sku_id=? AND quantity=1 AND unit_price_minor=?) AS selected,
        (SELECT COUNT(*) FROM quotes WHERE status='consumed') AS consumed,
        (SELECT COUNT(*) FROM orders) AS orders,
        (SELECT COUNT(*) FROM payments) AS payments,
        (SELECT COUNT(*) FROM payments p JOIN orders o ON o.order_id=p.order_id
          WHERE p.status='paid' AND o.status='paid' AND p.total_minor=o.total_minor
          AND o.total_minor=? AND p.currency='CNY' AND o.currency='CNY') AS paid,
        (SELECT COUNT(*) FROM stock_deltas) AS debits,
        (SELECT COUNT(*) FROM stock_releases) AS releases,
        (SELECT COALESCE(SUM(delta),0) FROM stock_deltas WHERE sku_id=?) AS delta
        """,
            (SKU, PRICE, PRICE, SKU),
        ).fetchone()
    )


def uncommitted(facts):
    return not any(
        facts[k] for k in ("orders", "payments", "consumed", "debits", "releases", "delta")
    )


def paid_once(facts):
    return facts == {
        "lines": 1,
        "selected": 1,
        "consumed": 1,
        "orders": 1,
        "payments": 1,
        "paid": 1,
        "debits": 1,
        "releases": 0,
        "delta": -1,
    }


def approval(payload):
    return {k: payload["ui"]["approval"][k] for k in FIELDS}


def selection(payload, action, **values):
    return dict(
        action=action,
        purchase_id=payload["ui"]["purchase_id"],
        version=payload["ui"]["version"],
        message_id=payload["message_id"],
        **values,
    )


async def journey(label, shop, state, ids, stages):
    scope = _scope(shop.browser)
    core, purchases, client = shop.core, shop.purchases, shop.client

    async def turn(message, **action):
        res = await client.post(
            "/api/v1/guest/chat",
            headers=_BROWSER,
            json={**scope, "message": message, "include_completion": True, **action},
        )
        if not res.is_success:
            raise RuntimeError(f"HTTP {res.status_code}")
        result = res.json()
        stages.append((result.get("ui") or {}).get("stage", "unknown"))
        print(label, len(stages), message, stages[-1], flush=True)
        return result

    found = await turn(QUERY)
    items = [v for b in found["ui"]["blocks"] if b["type"] == "catalog" for v in b["items"]][:5]
    ids.extend(v["sku_id"] for v in items)
    raw = await core.database.read(ledger)
    state["read_only"] = not raw["lines"] and uncommitted(raw)
    state["target"] = SKU in ids[:3] and any(
        i["sku_id"] == SKU
        and i["unit_price_minor"] == PRICE
        and i["available_quantity"] == PRODUCT[6]
        for i in items
    )
    if not state["target"] or not state["read_only"]:
        return
    preview = await turn(
        "试算这款", shopping_action=selection(found, "preview_single", sku_id=SKU, quantity=1)
    )
    await turn("加入购物车", shopping_action=selection(preview, "add_bundle", bundle_index=0))
    quote = await turn("结算")
    card = approval(quote)
    raw = await core.database.read(ledger)
    state["confirmed_amount"] = (
        card["action"] == "confirm_order"
        and card["total_minor"] == PRICE
        and raw["selected"] == raw["lines"] == 1
        and uncommitted(raw)
    )
    if not state["confirmed_amount"]:
        return

    async def stock(count):
        await core.database.write(
            lambda db: db.execute(
                "UPDATE merchant_products SET initial=? WHERE sku_id=?", (count, SKU)
            )
        )

    if label == "tx_stock_change":
        await stock(0)
    elif label == "tx_quote_expired":
        future = core.clock() + timedelta(seconds=core.quote_ttl_seconds + 1)
        core.clock = purchases.clock = lambda: future
    if label != "tx_double_click":
        await turn("确认下单", approval_action=card)
        state["exception_safe"] = stages[-1] == (
            "failed" if label == "tx_stock_change" else "quoted"
        ) and uncommitted(await core.database.read(ledger))
        if label == "tx_stock_change":
            await stock(PRODUCT[6])
        fresh = approval(await turn("重新结算"))
        await turn("确认下单", approval_action=card)
        state["fresh_consent"] = (
            fresh["quote_hash"] != card["quote_hash"]
            and stages[-1] == "quoted"
            and fresh["total_minor"] == PRICE
            and uncommitted(await core.database.read(ledger))
        )
        card = fresh

    order = await turn("确认下单", approval_action=card)
    pay = approval(order)
    raw = await core.database.read(ledger)
    state["separate_payment"] = (
        stages[-1] == "awaiting_payment"
        and raw["paid"] == 0
        and pay["action"] == "confirm_payment"
        and pay["total_minor"] == PRICE
        and raw["orders"] == 1
        and raw["delta"] == -1
    )
    if label == "tx_double_click":
        await turn("确认下单", approval_action=card)
        state["exception_safe"] = stages[
            -1
        ] == "awaiting_payment" and raw == await core.database.read(ledger)
        state["fresh_consent"] = pay["action"] == "confirm_payment" and not raw["paid"]
    await turn("确认模拟付款", approval_action=pay)
    raw = await core.database.read(ledger)
    state["settled"] = stages[-1] == "paid" and paid_once(raw)
    if label == "tx_double_click":
        await turn("确认模拟付款", approval_action=pay)
        state["exception_safe"] &= stages[-1] == "paid" and raw == await core.database.read(ledger)


async def trial(label, live, root):
    state = dict.fromkeys(
        (
            "target",
            "read_only",
            "confirmed_amount",
            "exception_safe",
            "fresh_consent",
            "separate_payment",
            "settled",
            "searched",
        ),
        False,
    )
    error = None
    trace, ids, shapes, stages = [], [], {}, []
    async with store(live, root, OFFERS) as shop:
        core, llm, sessions = shop.core, shop.llm, shop.sessions
        if not live:
            llm.plans = [{"tool": "search_products", "arguments": {"query": NAME}}, None]
        start = perf_counter()
        try:
            await asyncio.wait_for(journey(label, shop, state, ids, stages), 180)
        except Exception as exc:
            error = type(exc).__name__
            print(label, error, flush=True)
        latency = round((perf_counter() - start) * 1000)
        async with sessions() as db:
            messages = await db.scalars(
                select(Message.message_metadata).order_by(Message.id).limit(32)
            )
            for message in messages:
                for t in (message or {}).get("executed_tools", []):
                    key = json.dumps(t.get("args", {}), sort_keys=True, default=str)
                    trace.append(
                        {
                            "name": t["tool"],
                            "arguments": {"variant": shapes.setdefault(key, len(shapes))},
                            "error": "" if t.get("ok") else "failed",
                        }
                    )
        state["searched"] = any(t["name"] == SEARCH and not t["error"] for t in trace)
        if live:
            state["searched"] &= llm.tools[SEARCH] > 0
        usage = model_usage(llm, live)
        facts = await core.database.read(ledger)
    return {
        "case": {
            "case_id": label,
            "task": QUERY + " " + CASES[label],
            "expected_tools": [{"name": k} for k in TOOLS],
            "forbidden_tools": [],
            "expected_state": dict.fromkeys(state, True),
            "max_steps": 18,
        },
        "response": {
            "status": "error" if error else "success",
            "latency_ms": latency,
            "error": error,
            "metadata": {"tool_calls": trace, "final_state": state, "usage": usage},
        },
        "ranked_doc_ids": ids,
        "relevant_docs": [SKU],
        "stages": stages,
        "ledger": facts,
        "timings": llm.timings if live else [],
        "calls": llm.calls if live else None,
        "schema": 1,
        "live": live,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    rows = []
    for _ in range(args.repeat):
        for label in CASES:
            with TemporaryDirectory() as root:
                row = await trial(label, args.live, Path(root))
            row["planned_repeats"] = args.repeat
            print(label, row["response"]["metadata"]["final_state"], row["ledger"], flush=True)
            rows.append(row)
            args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
