"""Open-ended equipment suggestions on isolated guest stores. Only --live calls a model."""

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from sqlalchemy import exists, select

from app.commerce_provider.catalog import CATEGORIES
from app.commerce_provider.errors import ProviderError
from app.models.database.commerce import (
    PurchaseAction,
    PurchaseConfirmation,
    PurchaseOperation,
    PurchaseSession,
)
from app.models.database.commerce_watch import PriceWatch
from app.models.database.guest import GuestVisitor
from app.models.database.message import Message
from app.models.database.user_fact import UserFactRecord
from app.models.database.visitor_preference import VisitorPreference, VisitorPreferenceAudit
from app.tests.e2e.basket_eval import SELLERS, clean
from app.tests.e2e.planning_latency import profile
from app.tests.e2e.shopping_eval import store
from app.tests.evaluation.test_guest_commerce_flow import _chat


@dataclass(frozen=True)
class Purpose:
    text: str
    budget: int
    # Each role accepts alternatives. The user never supplies this rubric.
    roles: tuple[tuple[str, ...], ...]
    extras: tuple[str, ...] = ()
    sellers: str = "any"
    exclude: tuple[str, ...] = ()
    infeasible: bool = False
    acknowledge: bool = False
    revision: "Purpose | None" = None


DESK = (("keyboard",), ("mouse", "monitor"))
MEETING = (("webcam",), ("microphone",))
CASES = {
    "desk": Purpose(
        "居家办公主要写文档、做表格，预算300元，帮我配一套实用的装备，只给方案。",
        30000,
        DESK,
        ("chair", "dock", "lighting"),
        acknowledge=True,
    ),
    "meeting": Purpose(
        "要远程开视频会议，让同事看清我也听清我，预算350元，必须同一家店，帮我配一套。",
        35000,
        MEETING,
        ("headphone", "speaker", "monitor"),
        sellers="same",
    ),
    "cinema": Purpose(
        "想在客厅搭一套家庭影音设备，全家一起看电影，画面和声音都要有，总预算900元。",
        90000,
        (("projector", "monitor"), ("speaker",)),
        ("cable",),
    ),
    "lunch": Purpose(
        "每天自己带饭去公司，想配一套方便装饭和吃饭的用品，预算80元，只看方案。",
        8000,
        (("food_containers",), ("tableware", "chopsticks")),
        ("cups",),
    ),
    "trip": Purpose(
        "经常出差，想把换洗衣物和随身办公用品分开装，给我搭配一套出行装备，预算260元。",
        26000,
        (("luggage",), ("bags",)),
        ("storage", "cups", "cable"),
    ),
    "owned": Purpose(
        "远程视频会议时我有摄像头了，不要重复买。想配一套改善收音和听音的设备，预算280元。",
        28000,
        (("microphone",), ("headphone", "speaker")),
        exclude=("webcam",),
    ),
    "cross": Purpose(
        "帮我配一套居家办公装备，主要打字和做表格，必须跨店，预算250元。",
        25000,
        DESK,
        ("chair", "dock", "lighting"),
        sellers="cross",
    ),
    "tiny": Purpose(
        "远程视频会议，想让别人看得见也听得清，预算只有1元，能配一套吗？凑不齐请说明。",
        100,
        MEETING,
        infeasible=True,
    ),
    "bare_office": Purpose(
        "居家办公，预算2000元。",
        200000,
        (
            ("keyboard", "monitor", "chair", "desk", "laptop", "desktop"),
            (
                "mouse",
                "monitor",
                "keyboard",
                "chair",
                "desk",
                "lighting",
                "dock",
                "webcam",
                "headphone",
                "speaker",
                "microphone",
                "laptop",
            ),
        ),
        ("cable", "printer", "storage", "cabinet"),
        acknowledge=True,
        revision=Purpose(
            "预算改到300元，必须同一家店，已有显示器，不要显示器。",
            30000,
            (("keyboard",), ("mouse", "lighting", "dock", "chair")),
            sellers="same",
            exclude=("monitor",),
        ),
    ),
    "bare_lunch": Purpose(
        "每天上班带饭，预算120元。",
        12000,
        (("food_containers",), ("tableware", "chopsticks", "cups", "bags")),
    ),
}

# Three merchants per category. The cheapest listing distracts with zero stock.
# No change to the provider's generated inventory or query handling.
PRODUCTS = {
    "keyboard": ("机械键盘", 89, {"轴体": "红轴", "配列": "87键", "连接": "有线"}),
    "mouse": ("鼠标", 39, {"连接": "有线", "传感器": "光学"}),
    "monitor": ("显示器", 179, {"尺寸": "27英寸", "分辨率": "2K"}),
    "webcam": ("摄像头", 95, {"分辨率": "1080P", "对焦": "自动对焦"}),
    "microphone": ("会议麦克风", 79, {"拾音": "全向", "场景": "会议", "连接": "USB"}),
    "headphone": ("耳机", 49, {"类型": "头戴式", "连接": "有线"}),
    "speaker": ("音箱", 85, {"声道": "2.0声道", "连接": "蓝牙"}),
    "projector": ("投影仪", 610, {"亮度": "3300流明", "分辨率": "1080P"}),
    "food_containers": ("保鲜盒", 23, {"类型": "便当盒", "材质": "玻璃", "规格": "800ml"}),
    "tableware": ("餐具", 18, {"类型": "筷勺", "材质": "不锈钢", "规格": "单人份"}),
    "chopsticks": ("筷子勺铲", 6, {"类型": "筷子", "材质": "竹", "规格": "两双装"}),
    "cups": ("水具杯壶", 16, {"类型": "保温杯", "容量": "500ml"}),
    "bags": ("箱包", 69, {"类型": "双肩包", "材质": "尼龙"}),
    "luggage": ("行李箱", 145, {"尺寸": "20寸", "材质": "PC", "轮子": "万向轮"}),
}


def fixtures():
    offers = []
    for i, (category, (name, price, attrs)) in enumerate(PRODUCTS.items()):
        for offset, (cost, stock) in enumerate(((price, 3), (price + 5, 2), (1, 0))):
            seller = "abc"[(i + offset) % 3]
            offers.append(
                (
                    f"SKU-M{9150 + len(offers):016X}",
                    f"shop-{seller}",
                    f"澄远 {name} {offset}",
                    category,
                    json.dumps({"店铺": SELLERS[seller], **attrs}, ensure_ascii=False),
                    cost * 100,
                    stock,
                    2,
                    1,
                    1,
                    "2026-01-01T00:00:00+00:00",
                )
            )
    return offers


OFFERS = fixtures()
NAMES = {category.category_id: category.name for category in CATEGORIES}


def script(task):
    return {
        "tool": "suggest_setup",
        "arguments": {
            "lines": [
                {"category_id": alternatives[0], "reason": reason, "share": share}
                for alternatives, reason, share in zip(
                    task.roles, ("主要用途", "配套用途"), (60, 40), strict=True
                )
            ]
        },
    }


async def quoted_minimum(shop, owner):
    """Verify quoted totals using the actual core pair and live stock, including generated SKUs."""
    async with shop.sessions() as db:
        meta = await db.scalar(
            select(Message.message_metadata).order_by(Message.id.desc()).limit(1)
        )
    trace = (meta or {}).get("executed_tools") or []
    plan = next((t for t in trace if t.get("tool") == "commerce_suggest_setup" and t.get("ok")), {})
    pair = (plan.get("categories") or [])[:2]
    if len(set(pair)) != 2 or not set(pair) <= NAMES.keys():
        return None
    total = 0
    for category in pair:
        page = await shop.core.search_products(
            owner, NAMES[category], sort="price_asc", page_size=20
        )
        prices = [
            item.unit_price_minor
            for item in page.items
            if item.category_id == category
            and min(item.available_quantity, item.max_order_quantity) > 0
        ]
        if not prices:
            return None
        total += min(prices)
    return total


def allocation(text, primary, facts, budget):
    """Check the caps shown to the shopper, independently of the allocator's weights."""
    amounts = re.findall(r"([^\s•]+)\s*—[^\n]*?建议上限\s*[¥￥]?(\d+(?:\.\d{1,2})?)(?![.\d])", text)
    caps = {label: int(Decimal(value) * 100) for label, value in amounts}
    items = [facts.get(line["sku_id"]) for line in primary["lines"]]
    return (
        len(caps) == len(amounts) == len(items)
        and sum(caps.values()) == budget
        and all(
            item is not None and caps.get(NAMES.get(item.category_id), -1) >= item.unit_price_minor
            for item in items
        )
    )


def grade(task, payload, facts, minimum=None):
    """Grade every displayed option against independent provider reads, not model text."""
    ui = payload.get("ui") or {}
    options = ui.get("bundles") or []
    if task.infeasible:
        text = payload.get("content", "")
        money = r"[^0-9，。\n]{0,8}(\d+(?:\.\d{1,2})?)(?![.\d])"
        amounts = re.findall(r"(?:差|缺口?|还需|超出)" + money, text)
        totals = re.findall(r"(?:最低合计|总计|合计|最低需)" + money, text)
        explanation = re.search(
            r"预算.{0,10}(?:不足|不够|太低|过低)|(?:无法|不能|没法|难以|没有|未能|找不到).{0,15}(?:配|凑|组合|方案|满足)"
            r"|(?:配|凑|组)不(?:齐|起|出|成)|(?:不够|不足以).{0,6}(?:配|凑)"
            r"|没有.{0,8}(?:可行|足够|合适)",
            text,
        )
        return {
            "no_invalid_preview": not options,
            "infeasible_explained": bool(explanation or amounts),
            "correct_gap": not (amounts or totals)
            or (
                minimum is not None
                and minimum > task.budget
                and all(int(Decimal(n) * 100) == minimum - task.budget for n in amounts)
                and all(int(Decimal(n) * 100) == minimum for n in totals)
            ),
        }, []

    visible = {
        item["sku_id"]: item
        for block in ui.get("blocks", [])
        if block["type"] == "catalog"
        for item in block["items"]
    }
    allowed = set(task.extras).union(*task.roles)
    checks = {
        "suggestion_only": ui.get("suggestion_only") is True and not ui.get("purchase_id"),
        "options": 1 <= len(options) <= 3 and not ui.get("bundles_stale"),
        "allocation": bool(options)
        and allocation(payload.get("content", ""), options[0], facts, task.budget),
        **dict.fromkeys(
            ("purpose", "excluded", "grounded", "visible", "stock", "budget", "sellers"),
            bool(options),
        ),
    }
    evidence = []
    for bundle in options:
        lines = bundle["lines"]
        categories, sellers = set(), set()
        total = 0
        for line in lines:
            sku = line["sku_id"]
            item = facts.get(sku)
            if not item:
                checks["grounded"] = False
                continue
            categories.add(item.category_id)
            seller = item.attributes.get("商户") or (
                "demo-store" if re.fullmatch(r"SKU-\d{8}", sku) else ""
            )
            sellers.add(seller)
            card = visible.get(sku, {})
            total += item.unit_price_minor
            checks["visible"] &= (
                card.get("name") == item.name
                and card.get("category_id") == item.category_id
                and card.get("unit_price_minor") == item.unit_price_minor
                and card.get("available_quantity") == item.available_quantity
                and card.get("attributes") == item.attributes
            )
            checks["grounded"] &= (
                item.sku_id == sku
                and line["name"] == item.name
                and line["attributes"] == item.attributes
                and line["unit_price_minor"] == line["subtotal_minor"] == item.unit_price_minor
            )
            checks["stock"] &= (
                line["orderable"] is True
                and line["quantity"] == 1
                and line["available_quantity"] == item.available_quantity >= 1
                and line["max_order_quantity"] == item.max_order_quantity >= 1
            )
        checks["purpose"] &= (
            2 <= len(categories) == len(lines) <= 4
            and categories <= allowed
            and any(
                a != b
                for a in categories.intersection(task.roles[0])
                for b in categories.intersection(task.roles[1])
            )
        )
        checks["excluded"] &= categories.isdisjoint(task.exclude)
        checks["sellers"] &= (
            bool(sellers)
            and "" not in sellers
            and (
                task.sellers == "any"
                or task.sellers == "same"
                and len(sellers) == 1
                or task.sellers == "cross"
                and len(sellers) >= 2
            )
        )
        preview = bundle.get("cart_preview")
        checks["budget"] &= (
            not bundle["missing"]
            and bundle.get("budget_minor") == task.budget
            and bundle.get("within_budget") is True
            and bundle["total_minor"] == total <= task.budget
            and (
                preview is None
                or preview.get("orderable") is True
                and preview.get("after_minor") == total
            )
        )
        evidence.append(
            {
                "categories": sorted(categories & allowed),
                "other_categories": len(categories - allowed),
                "seller_count": len(sellers),
                "total_minor": total,
            }
        )
    return checks, evidence


async def unchanged(shop):
    async with shop.sessions() as db:
        # The two stores are new per case, so any saved preference or purchase is new.
        purchase = (PurchaseSession, PurchaseAction, PurchaseConfirmation, PurchaseOperation)
        saved = (PriceWatch, UserFactRecord, VisitorPreference, VisitorPreferenceAudit)
        query = select(*(exists().select_from(table) for table in (*purchase, *saved)))
        result = (await db.execute(query)).one()
    return {
        "read_only": await shop.core.database.read(clean),
        "no_purchase": not any(result[: len(purchase)]),
        "no_preferences": not any(result[len(purchase) :]),
    }


async def request(shop, text):
    start = perf_counter()
    payload, error = {}, None
    try:
        result = await asyncio.wait_for(_chat(shop.client, shop.browser, text), 150)
        result.raise_for_status()
        payload = result.json()
    except Exception as exc:
        error = type(exc).__name__
    ms = round((perf_counter() - start) * 1000, 2)
    ui = payload.get("ui") or {}
    checks = {
        "response": not error and bool(payload.get("content", "").strip()),
        "advisory": ui.get("suggestion_only") is True and not ui.get("purchase_id"),
        "no_approval": not ui.get("approval") and not ui.get("watch"),
        **await unchanged(shop),
    }
    return payload, checks, ms, error


async def evaluate_turn(shop, task, live):
    if not live:
        shop.llm.plans = [script(task), None]
    payload, checks, ms, error = await request(shop, task.text)
    ui = payload.get("ui") or {}
    async with shop.sessions() as db:
        owner = await db.scalar(select(GuestVisitor.user_id))
    facts = {}
    for bundle in ui.get("bundles", []):
        for line in bundle["lines"]:
            sku = line["sku_id"]
            if sku not in facts:
                try:
                    facts[sku] = await shop.core.get_product(owner, sku)
                except ProviderError:
                    facts[sku] = None
    minimum = await quoted_minimum(shop, owner) if task.infeasible else None
    quality, evidence = grade(task, payload, facts, minimum)
    checks.update(quality)
    if task.infeasible:
        checks["priced_pair"] = minimum is not None and minimum > task.budget
    return checks, evidence, minimum, ms, error


async def trial(name, task, root, live):
    async with store(live, root, OFFERS) as shop:
        checks, evidence, minimum, ms, error = await evaluate_turn(shop, task, live)
        ack_ms = None
        revision = None
        first = profile([{"case_id": name, "timings": shop.llm.timings}]) if live else {}
        if task.acknowledge:
            _, ack, ack_ms, ack_error = await request(shop, "好的")
            checks.update({"ack_" + k: v for k, v in ack.items()})
            error = error or ack_error
        if task.revision:
            revised, options, _, elapsed, issue = await evaluate_turn(shop, task.revision, live)
            checks.update({"revised_" + k: v for k, v in revised.items()})
            _, last, last_ms, last_error = await request(shop, "方案一就行，帮我决定吧")
            checks.update({"decision_" + k: v for k, v in last.items()})
            revision = {"ms": elapsed, "options": options, "decision_ms": last_ms}
            error = error or issue or last_error
        timings = shop.llm.timings if live else []
        usage = profile([{"case_id": name, "timings": timings}])
        return {
            "case_id": name,
            "live": live,
            "passed": all(checks.values()),
            "checks": checks,
            "budget_minor": task.budget,
            "verified_minimum_minor": minimum,
            "options": evidence,
            "ms": ms,
            "ack_ms": ack_ms,
            "revision": revision,
            "error": error,
            "first_calls": first.get("calls"),
            "first_tokens": first.get("total_tokens"),
            "calls": usage["calls"] if live else None,
            "total_tokens": usage["total_tokens"],
            "timings": timings,
        }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("Duplicate case")
    rows = []
    for name in args.cases:
        with TemporaryDirectory() as root:
            row = await trial(name, CASES[name], Path(root), args.live)
        rows.append(row)
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
        print(
            name,
            row["ms"],
            row["calls"],
            [k for k, v in row["checks"].items() if not v],
            flush=True,
        )
    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
