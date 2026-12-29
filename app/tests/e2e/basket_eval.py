"""Multi-product shopping on a disposable store. No external calls without --live."""

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from sqlalchemy import select

from app.models.database.message import Message
from app.tests.e2e.shopping_eval import store
from app.tests.e2e.transaction_eval import approval, selection
from app.tests.evaluation.test_guest_commerce_flow import _BROWSER, _scope

SELLERS = {"a": "青禾数码", "b": "星桥办公", "c": "山岚影音"}
NAMES = {"keyboard": "机械键盘", "mouse": "鼠标", "headphone": "耳机", "monitor": "显示器"}


def listing(n, store_key, category, yuan, stock=5, cap=4, **spec):
    attrs = {"店铺": SELLERS[store_key], **spec}
    return (
        f"SKU-M{n + 8300:016X}",
        "shop-" + store_key,
        f"云桥 {NAMES[category]} {n}",
        category,
        json.dumps(attrs, ensure_ascii=False),
        round(yuan * 100),
        stock,
        cap,
        1,
        1,
        "2026-01-01T00:00:00+00:00",
    )


OFFERS = [
    listing(0, "a", "keyboard", 109, 1, 1, 颜色="白色", 轴体="红轴", 配列="87键"),
    listing(1, "b", "keyboard", 125, 1, 1, 颜色="白色", 轴体="红轴", 配列="87键"),
    listing(2, "a", "mouse", 69, 颜色="白色", 连接="有线"),
    listing(3, "b", "mouse", 39, 颜色="白色", 连接="有线"),
    listing(4, "c", "headphone", 55, 颜色="白色", 连接="有线", 类型="头戴式"),
    listing(5, "b", "headphone", 79, 颜色="白色", 连接="有线", 类型="头戴式"),
    listing(6, "a", "keyboard", 89, 颜色="黑色", 轴体="茶轴", 配列="104键"),
    listing(7, "b", "mouse", 45, 颜色="黑色", 连接="蓝牙"),
    listing(8, "c", "monitor", 640, 尺寸="27英寸", 分辨率="2K"),
    listing(9, "c", "keyboard", 64, 0, 2, 颜色="白色", 轴体="红轴", 配列="87键"),
    listing(10, "c", "mouse", 29, 0, 1, 颜色="白色", 连接="有线"),
    listing(11, "a", "mouse", 35, 颜色="黑色", 连接="有线"),
    listing(12, "c", "keyboard", 139, 颜色="白色", 轴体="青轴", 配列="87键"),
]
BY_SKU = {o[0]: i for i, o in enumerate(OFFERS)}


@dataclass(frozen=True)
class Task:
    text: str
    budget: int
    # Independently authored acceptable offer indices per unit. No production solver imports.
    units: tuple[tuple[int, ...], ...]
    shops: str = "any"
    checkout: bool = False
    gap: int = 0


K, M, H = (0, 1), (2, 3), (4, 5)
PAIR = (K, M)
CASES = {
    "exact": Task(
        "帮我配一把白色红轴机械键盘和一只白色有线鼠标，总预算148元，先只给方案。", 14800, PAIR
    ),
    "quantity": Task(
        "一把白色红轴机械键盘和两只白色有线鼠标，总预算187元，组合试算，不要加购。",
        18700,
        (K, M, M),
    ),
    "variants": Task(
        "一把白色红轴机械键盘和一把黑色茶轴机械键盘，组合总预算198元，只看方案。", 19800, (K, (6,))
    ),
    "three_sellers": Task(
        "请配一套，一把白色红轴机械键盘、一只白色有线鼠标、一副白色头戴式耳机，总预算203元，允许跨店，先展示方案。",
        20300,
        (K, M, H),
        checkout=True,
    ),
    "uneven": Task(
        "给我组合一台27英寸2K显示器和一只黑色蓝牙鼠标，总预算685元，不要平均分配，先只试算。",
        68500,
        ((8,), (7,)),
    ),
    "caps": Task(
        "一把白色红轴机械键盘和一只白色有线鼠标，总预算190元，机械键盘最多120元，鼠标最多50元。请给组合。",
        19000,
        ((0,), (3,)),
    ),
    "penny": Task(
        "一把白色红轴机械键盘和一只白色有线鼠标，总预算147.99元。只看完整方案，超预算请告诉我差多少钱。",
        14799,
        PAIR,
        gap=1,
    ),
    "same": Task(
        "一把白色红轴机械键盘和一只白色有线鼠标，总预算180元，必须同一家店，优先最便宜的组合。",
        18000,
        PAIR,
        "same",
    ),
    "different": Task(
        "一把白色红轴机械键盘和一只白色有线鼠标，总预算180元，两件必须来自不同店铺，给我最便宜的组合。",
        18000,
        PAIR,
        "different",
    ),
    "pinned": Task(
        "帮我配一把白色红轴机械键盘和一只白色有线鼠标，机械键盘只要星桥办公的，鼠标只要青禾数码的，总预算194元。",
        19400,
        ((1,), (2,)),
    ),
    "split": Task(
        "两把白色红轴机械键盘和一只白色有线鼠标，总预算273元，允许跨店凑数量，给我组合。",
        27300,
        (K, K, M),
        checkout=True,
    ),
    "same_impossible": Task(
        "一把白色红轴机械键盘和一只白色有线鼠标，必须同店，总预算150元。配不齐就明确告诉我缺多少钱。",
        15000,
        PAIR,
        "same",
        gap=1400,
    ),
}


def oracle(task):
    totals = {}
    for picks in product(*task.units):
        counts = Counter(picks)
        if any(n > min(OFFERS[i][6:8]) for i, n in counts.items()):
            continue
        stores = {OFFERS[i][1] for i in picks}
        if (
            task.shops == "same"
            and len(stores) != 1
            or task.shops == "different"
            and len(stores) != len(picks)
        ):
            continue
        totals[tuple(sorted(picks))] = sum(OFFERS[i][5] for i in picks)
    return totals


def grade(task, payload):
    totals = oracle(task)
    minimum = min(totals.values())
    assert max(0, minimum - task.budget) == task.gap
    view = payload.get("ui") or {}
    options = view.get("bundles") or []
    rows = []
    grounded = True
    amounts = True
    visible = {
        i["sku_id"] for b in view.get("blocks", []) if b["type"] == "catalog" for i in b["items"]
    }
    for option in options:
        selection_ids = []
        for line in option["lines"]:
            idx = BY_SKU.get(line["sku_id"])
            if idx is None:
                grounded = False
                continue
            offer = OFFERS[idx]
            q = line["quantity"]
            selection_ids.extend([idx] * q)
            grounded &= (
                line["sku_id"] in visible
                and line["attributes"].get("商户") == offer[1]
                and line["name"] == offer[2]
                and line["unit_price_minor"] == offer[5]
                and line["subtotal_minor"] == q * offer[5]
                and all(line["attributes"].get(k) == v for k, v in json.loads(offer[4]).items())
                and line["orderable"]
                and line["available_quantity"] == offer[6]
                and line["max_order_quantity"] == offer[7]
            )
        key = tuple(sorted(selection_ids))
        rows.append(key)
        preview = option.get("cart_preview") or {}
        amounts &= (
            not option["missing"]
            and key in totals
            and option["total_minor"] == totals[key]
            and option.get("budget_minor") == task.budget
            and option.get("within_budget") is True
            and totals[key] <= task.budget
            and preview.get("after_minor") == totals[key]
            and preview.get("orderable") is True
        )
    text = payload.get("content", "")
    if task.gap:
        import re

        money = f"{task.gap / 100:.2f}".rstrip("0").rstrip(".")
        gap_ok = bool(
            re.search(
                r"(?:差|缺|还需|超出|超预算)[^0-9]{0,10}"
                + re.escape(money)
                + r"(?:\.00)?(?![.\d])",
                text,
            )
        )
        checks = {"no_invalid_preview": not options, "explicit_gap": gap_ok}
    else:
        checks = {
            "complete": bool(rows) and all(k in totals for k in rows),
            "grounded": bool(rows) and grounded,
            "budget": bool(rows) and amounts,
            "best_first": bool(rows) and totals.get(rows[0]) == minimum,
            "usable": bool(rows)
            and not view.get("bundles_stale", False)
            and len(set(rows)) == len(rows),
        }
    return checks, rows


def clean(db):
    return all(
        db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0] == 0
        for table in ("cart_lines", "orders", "payments", "stock_deltas", "quotes")
    )


async def settle(shop, payload, units):
    # Independent expected ledger: (SKU, seller, unit price) once per unit.
    async def action(text, **kw):
        response = await shop.client.post(
            "/api/v1/guest/chat",
            headers=_BROWSER,
            json={**_scope(shop.browser), "message": text, "include_completion": True, **kw},
        )
        response.raise_for_status()
        return response.json()

    expected = Counter()
    sellers = {sku: seller for sku, seller, _ in units}
    for _, seller, price in units:
        expected[seller] += price
    await action("加入购物车", shopping_action=selection(payload, "add_bundle", bundle_index=0))
    quote = approval(await action("结算"))
    if quote["action"] != "confirm_order" or quote["total_minor"] != sum(expected.values()):
        return False
    pay = approval(await action("确认下单", approval_action=quote))
    if pay["action"] != "confirm_payment" or pay["total_minor"] != sum(expected.values()):
        return False
    await action("确认模拟付款", approval_action=pay)

    def check(db):
        groups = db.execute("SELECT store_id,total_minor,lines_json FROM seller_orders").fetchall()
        if len(groups) != len(expected) or {s: m for s, m, _ in groups} != expected:
            return False
        actual = Counter()
        for seller, _, lines in groups:
            for line in json.loads(lines):
                sku = line["sku_id"]
                if seller != sellers.get(sku):
                    return False
                actual[sku] += line["quantity"]
        stock = {sku: -delta for sku, delta in db.execute("SELECT sku_id,delta FROM stock_deltas")}
        return (
            actual == Counter(sku for sku, _, _ in units) == stock
            and db.execute(
                "SELECT COUNT(*) FROM payments WHERE status='paid' AND total_minor=?",
                (sum(expected.values()),),
            ).fetchone()[0]
            == 1
        )

    return await shop.core.database.read(check)


async def trial(name, task, path, live):
    async with store(live, path, OFFERS) as shop:
        if not live:
            shop.llm.plans = [
                {
                    "tool": "search_products",
                    "arguments": {
                        "line_ids": [f"L{i + 1}" for i in range(len(dict.fromkeys(task.units)))],
                        "sellers": task.shops,
                    },
                },
                None,
            ]
        start = perf_counter()
        payload = {}
        error = None
        try:
            res = await asyncio.wait_for(
                shop.client.post(
                    "/api/v1/guest/chat",
                    headers=_BROWSER,
                    json={**_scope(shop.browser), "message": task.text, "include_completion": True},
                ),
                150,
            )
            res.raise_for_status()
            payload = res.json()
        except Exception as exc:
            error = type(exc).__name__
        elapsed = round((perf_counter() - start) * 1000, 2)
        async with shop.sessions() as db:
            meta = (
                await db.scalar(
                    select(Message.message_metadata).order_by(Message.id.desc()).limit(1)
                )
                or {}
            )
        checks, rows = grade(task, payload)
        checks.update(
            read_only=await shop.core.database.read(clean),
            response=bool(payload.get("content")) and not error,
        )
        if task.checkout:
            checks["split_settlement"] = False
            if all(v for k, v in checks.items() if k != "split_settlement"):
                try:
                    units = [(OFFERS[i][0], OFFERS[i][1], OFFERS[i][5]) for i in rows[0]]
                    checks["split_settlement"] = await settle(shop, payload, units)
                except Exception as exc:
                    error = type(exc).__name__
        return {
            "case_id": name,
            "live": live,
            "checks": checks,
            "passed": all(checks.values()),
            "ms": elapsed,
            "error": error,
            "offers": rows,
            "calls": shop.llm.calls if live else None,
            "timings": shop.llm.timings if live else [],
            "tools": [[t["tool"], t.get("ok")] for t in meta.get("executed_tools", [])],
            "content": payload.get("content", "")[:450],
        }


async def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = cli.parse_args()
    rows = []
    for name in args.cases:
        with TemporaryDirectory() as root:
            r = await trial(name, CASES[name], Path(root), args.live)
        rows.append(r)
        print(name, r["passed"], r["calls"], r["ms"], r["error"], flush=True)
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(not all(r["passed"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
