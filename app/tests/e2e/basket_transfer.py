"""Additional combinations from the unmodified generator, including a mixed checkout."""

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.tests.e2e.basket_eval import OFFERS, clean, settle
from app.tests.e2e.shopping_eval import store
from app.tests.evaluation.test_guest_commerce_flow import _BROWSER, _scope


@dataclass(frozen=True)
class Scenario:
    text: str
    budget: int
    minimum: int
    categories: dict[str, dict[str, str]]
    policy: str = "any"


CASES = {
    "lunch": Scenario(
        "餐具、保鲜盒各一件，新增预算共120元，必须同店，先试算。",
        12000,
        9800,
        {"tableware": {}, "food_containers": {}},
        "same",
    ),
    "accessories": Scenario(
        "一根1米USB-C数据线和一个8合1扩展坞，总预算300元，数据线最多40元。",
        30000,
        26300,
        {"cable": {"接口": "USB-C", "长度": "1米"}, "dock": {"接口": "8合1"}},
    ),
    "mixed": Scenario(
        "一把白色红轴机械键盘和一根USB-C数据线，总预算145元，必须来自不同商户。",
        14500,
        14100,
        {"keyboard": {"轴体": "红轴", "颜色": "白色"}, "cable": {"接口": "USB-C"}},
        "different",
    ),
    "conference": Scenario(
        "一台摄像头、一台音箱、一根数据线、一个扩展坞，总预算1000元，先展示组合。",
        100000,
        99100,
        {"webcam": {}, "speaker": {}, "cable": {}, "dock": {}},
    ),
}


async def trial(name, task, root, live):
    async with store(live, root, OFFERS if name == "mixed" else []) as shop:
        if not live:
            shop.llm.plans = [
                {
                    "tool": "search_products",
                    "arguments": {
                        "line_ids": [f"L{i + 1}" for i in range(len(task.categories))],
                        "sellers": task.policy,
                    },
                }
            ]
        start = perf_counter()
        response = await asyncio.wait_for(
            shop.client.post(
                "/api/v1/guest/chat",
                headers=_BROWSER,
                json={**_scope(shop.browser), "message": task.text, "include_completion": True},
            ),
            150,
        )
        ms = round((perf_counter() - start) * 1000, 2)
        response.raise_for_status()
        payload = response.json()
        view = payload.get("ui") or {}
        options = view.get("bundles") or []
        visible = {
            i["sku_id"]
            for block in view.get("blocks", [])
            if block["type"] == "catalog"
            for i in block["items"]
        }
        checks = {
            "complete": 1 <= len(options) <= 3 and not view.get("bundles_stale"),
            "read_only": await shop.core.database.read(clean),
            "best_first": bool(options) and options[0]["total_minor"] == task.minimum,
            "verified": bool(options),
        }
        chosen = []
        for option in options:
            units = []
            categories = []
            for line in option["lines"]:
                sku = line["sku_id"]
                item = await shop.purchases.port.get_product(1, sku)
                seller = item.attributes.get("商户", "demo-store")
                units.append((sku, seller, item.unit_price_minor))
                categories.append(item.category_id)
                checks["verified"] &= (
                    sku in visible
                    and line["quantity"] == 1
                    and line["orderable"]
                    and item.available_quantity >= 1
                    and line["attributes"] == item.attributes
                    and item.unit_price_minor == line["unit_price_minor"] == line["subtotal_minor"]
                    and all(
                        item.attributes.get(k) == v
                        for k, v in task.categories.get(item.category_id, {}).items()
                    )
                    and (
                        name != "accessories"
                        or item.category_id != "cable"
                        or item.unit_price_minor <= 4000
                    )
                )
            if not chosen:
                chosen = units
            total = sum(u[2] for u in units)
            checks["verified"] &= (
                not option["missing"]
                and sorted(categories) == sorted(task.categories)
                and task.minimum <= total <= task.budget == option["budget_minor"]
                and option["total_minor"] == total == option["cart_preview"]["after_minor"]
                and option["cart_preview"]["orderable"]
                and {u[1] for u in units}
                == ({"demo-store", "shop-a"} if name == "mixed" else {"demo-store"})
            )
        if name == "mixed":
            checks["split_settlement"] = all(checks.values()) and await settle(
                shop, payload, chosen
            )
        return {
            "case_id": name,
            "live": live,
            "passed": all(checks.values()),
            "checks": checks,
            "top_minor": options[0]["total_minor"] if options else None,
            "ms": ms,
            "calls": shop.llm.calls if live else None,
            "model": next((e["model"] for e in shop.llm.timings if e.get("model")), None)
            if live
            else None,
        }


async def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    rows = []
    for name, task in CASES.items():
        with TemporaryDirectory() as d:
            row = await trial(name, task, Path(d), args.live)
        rows.append(row)
        print(row, flush=True)
        args.output.write_text(json.dumps(rows, indent=2))
    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
