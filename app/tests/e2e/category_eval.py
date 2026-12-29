"""Cross-category guest searches with real catalog vocabulary and isolated inventory."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from app.tests.e2e.shopping_eval import trial


class Request(NamedTuple):
    category: str
    name: str
    budget_yuan: int
    task: str
    expected: dict[str, str]
    alternatives: dict[str, str]


# Budgets deliberately sit below the cheapest generated alternative. The live
# catalog still participates, so dropping a cap can surface a virtual product.
REQUESTS = [
    Request(
        "keyboard",
        "机械键盘",
        220,
        "帮我找白色的87键红轴机械键盘，价格不超过220元，只看现货，先别加购。",
        {"颜色": "白色", "配列": "87键", "轴体": "红轴"},
        {"颜色": "黑色", "配列": "104键", "轴体": "青轴"},
    ),
    Request(
        "chair",
        "人体工学椅",
        900,
        "想换一把人体工学椅，必须是网布、带头枕、可调腰托。预算900元。只推荐有货的，先不买。",
        {"材质": "网布", "头枕": "带头枕", "腰托": "可调腰托"},
        {"材质": "皮质", "头枕": "无头枕", "腰托": "标准腰托"},
    ),
    Request(
        "tea_coffee",
        "茶叶咖啡",
        55,
        "茶叶咖啡里有哪些云南的250g咖啡豆？只看55元以内的现货，别加购物车。",
        {"类型": "咖啡豆", "产地": "云南", "规格": "250g"},
        {"类型": "红茶", "产地": "进口", "规格": "500g"},
    ),
    Request(
        "luggage",
        "行李箱",
        300,
        "出差用的行李箱，必须是20寸、铝框、万向轮，预算300元，只看有现货的，不要下单。",
        {"尺寸": "20寸", "材质": "铝框", "轮子": "万向轮"},
        {"尺寸": "24寸", "材质": "布面", "轮子": "飞机轮"},
    ),
    Request(
        "sneakers",
        "休闲运动鞋",
        230,
        "找一双网面防滑的休闲运动鞋，只要42码，不能超过230元，只看现货，先别加购。",
        {"鞋面": "网面", "功能": "防滑", "鞋码": "42"},
        {"鞋面": "皮革", "功能": "缓震", "鞋码": "41"},
    ),
    Request(
        "perfume",
        "香水",
        120,
        "香水预算120元。只要木质香调、EDP、50ml的现货，查一下价格和库存，不要加购。",
        {"香调": "木质", "浓度": "EDP", "规格": "50ml"},
        {"香调": "花香", "浓度": "EDT", "规格": "30ml"},
    ),
]


def fixtures():
    offers, cases = [], []
    for request in REQUESTS:
        cap = request.budget_yuan * 100
        # A one-attribute mismatch for each hard requirement, a cheaper sold-out
        # alternative, the correct offer right at the cap and one a cent too high.
        variants = [
            ({**request.expected, key: value}, cap - 100 * (i + 1), 3)
            for i, (key, value) in enumerate(request.alternatives.items())
        ] + [
            (request.expected, cap - 500, 0),
            (request.expected, cap, 2),
            (request.expected, cap + 1, 4),
        ]
        target = len(offers) + len(variants) - 2
        cases.append(("cat_" + request.category, request.task, request.name, cap, [target]))
        for variant, (attributes, price, stock) in enumerate(variants):
            offers.append(
                (
                    f"SKU-M{1000 + len(offers):016X}",
                    f"shop-{variant % 2}",
                    f"云程 {request.name} {variant + 1}",
                    request.category,
                    json.dumps(attributes, ensure_ascii=False),
                    price,
                    stock,
                    2,
                    1,
                    1,
                    "2026-01-01T00:00:00+00:00",
                )
            )
    return offers, cases


OFFERS, CASES = fixtures()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--case", choices=[c[0] for c in CASES], action="append")
    args = parser.parse_args()
    rows = []
    for _ in range(args.repeat):
        for case in CASES:
            if args.case and case[0] not in args.case:
                continue
            with TemporaryDirectory() as root:
                row = await trial(case, args.live, Path(root), offers=OFFERS, strict=True)
            row["planned_repeats"] = args.repeat
            rows.append(row)
            args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
            print(case[0], row["response"]["metadata"]["final_state"], flush=True)


if __name__ == "__main__":
    asyncio.run(main())
