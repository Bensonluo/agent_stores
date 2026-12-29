"""Score whole guest conversations, keeping each check tied to its original turn."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.tests.e2e.shopping_eval import SEARCH, check_cards, collect_turn, model_usage, store


def offer(index, category, name, price, **attributes):
    return (
        f"SKU-M{index + 500:016X}",
        f"shop-{index % 2}",
        f"云栖 {index} {name}",
        category,
        json.dumps({"品牌": "云栖", **attributes}, ensure_ascii=False),
        price * 100,
        5,
        2,
        1,
        1,
        "2026-01-01T00:00:00+00:00",
    )


OFFERS = [
    offer(0, "keyboard", "机械键盘", 109, 颜色="白色", 配列="87键", 轴体="茶轴", 连接="蓝牙"),
    offer(1, "keyboard", "机械键盘", 119, 颜色="黑色", 配列="87键", 轴体="茶轴", 连接="蓝牙"),
    offer(2, "keyboard", "机械键盘", 129, 颜色="白色", 配列="104键", 轴体="红轴", 连接="蓝牙"),
    offer(3, "keyboard", "机械键盘", 179, 颜色="黑色", 配列="87键", 轴体="红轴", 连接="有线"),
    offer(4, "mouse", "鼠标", 59, 颜色="白色", 连接="有线", 传感器="光学"),
    offer(5, "mouse", "鼠标", 79, 颜色="黑色", 连接="蓝牙", 传感器="光学"),
    offer(6, "mouse", "鼠标", 99, 颜色="白色", 连接="蓝牙", 传感器="光学"),
]
# Gold is a set of acceptable cards, not the planner's search arguments.
CASES = {
    "dialog_budget": [
        ("看看云栖机械键盘，预算180元，只看价格，不要加购。", "机械键盘", 180, [0, 1, 2, 3]),
        ("刚才的预算改成110元，重新找一下。", "机械键盘", 110, [0]),
        ("现在可以到130元了，只要104键的那款，先别加购。", "机械键盘", 130, [2]),
    ],
    "dialog_revision": [
        ("帮我找云栖机械键盘，必须是白色、87键，最多130元。", "机械键盘", 130, [0]),
        ("颜色换成黑色，配列和预算都不改，重新查。", "机械键盘", 130, [1]),
        ("还是回到最开始的白色，其他要求不变，查下现货。", "机械键盘", 130, [0]),
    ],
    "dialog_switch": [
        ("找云栖鼠标，只要有线的，不超过60元，先不购买。", "鼠标", 60, [4]),
        ("鼠标先不看了。帮我找云栖机械键盘，要蓝牙的，预算120元。", "机械键盘", 120, [0, 1]),
        ("这个键盘只看黑色，其他条件不变，查下价格和库存。", "机械键盘", 120, [1]),
    ],
}


async def journey(label, live, root):
    steps = CASES[label]
    turns, trace, shapes, state = [], [], {}, {}
    async with store(live, root, OFFERS) as shop:
        llm = shop.llm
        for i, (task, category, cap, indexes) in enumerate(steps, 1):
            plan = {"tool": "search_products", "arguments": {"query": "云栖 " + category}}
            before = llm.calls if live else 0
            items, tools, changed, ms, error, ok = await collect_turn(
                shop, task, plan, live, shapes
            )
            trace.extend(tools)
            checks, ids, relevant = check_cards(items, OFFERS, cap * 100, indexes, True)
            checks.update(response=ok, unchanged=not changed)
            state.update({f"turn_{i}_{k}": v for k, v in checks.items()})
            turns.append(
                {
                    "turn": i,
                    "latency_ms": ms,
                    "error": error,
                    "ranked_doc_ids": ids,
                    "relevant_docs": relevant,
                    "checks": checks,
                    "tools": [t["name"] for t in tools],
                    "calls": llm.calls - before if live else None,
                }
            )
            print(label, i, turns[-1], flush=True)
        state["searched"] = any(t["name"] == SEARCH and not t["error"] for t in trace)
        return {
            "case": {
                "case_id": label,
                "task": "\n".join(s[0] for s in steps),
                "expected_tools": [{"name": SEARCH}],
                "forbidden_tools": [
                    "commerce_edit_cart",
                    "commerce_prepare_checkout",
                    "commerce_commit_checkout",
                    "commerce_mock_pay",
                ],
                "expected_state": dict.fromkeys(state, True),
                "max_steps": 10 * len(steps),
            },
            "response": {
                "status": "success" if all(t["checks"]["response"] for t in turns) else "error",
                "error": next((t["error"] for t in turns if t["error"]), None),
                "latency_ms": sum(t["latency_ms"] for t in turns),
                "metadata": {
                    "tool_calls": trace,
                    "final_state": state,
                    "usage": model_usage(llm, live),
                },
            },
            "turns": turns,
            "timings": llm.timings if live else [],
            "calls": llm.calls if live else None,
            "schema": 2,
            "live": live,
        }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    rows = []
    for _ in range(args.repeat):
        for label in [args.case] if args.case else CASES:
            with TemporaryDirectory() as root:
                row = await journey(label, args.live, Path(root))
            row["planned_repeats"] = args.repeat
            rows.append(row)
            args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
