"""A shortlist size is not a physical unit count or a requested specification."""

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.services.commerce.candidate_request import requested_candidates
from app.tests.evaluation.test_guest_catalog_constraints import _catalog as _catalog
from app.tests.evaluation.test_guest_commerce_flow import ShopHttp, _boot, _chat, _turn_payload, _ui
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize(
    ("message", "count"),
    [
        ("先看一款。", 1),
        ("要买三件，推荐两款供我选", 2),
        ("请推荐 ３ 个候选，600元以内", 3),
        ("帮我挑四款不同型号", 4),
        ("给我五种备选", 5),
        ("I'd like one option", 1),
        ("Buy 3 units, but show me two different models", 2),
        ("Top 3 under 500", 3),
        ("Give me four choices", 4),
        ("Recommend exactly five options", 5),
        ("别推荐两款，改成三款", 3),
    ],
)
def test_explicit_selection_size(message: str, count: int) -> None:
    request = requested_candidates(message)
    assert request and request.count == count


@pytest.mark.parametrize(
    "message",
    [
        "买三台，给我看规格",
        "同一款买3件",
        "选第 2 款",
        "给我看同一款其他颜色",
        "推荐三种颜色",
        "预算三百元，买两副",
        "3.5毫米，推荐防水的",
        "给我找一下",
        "比较这三款",
        "推荐 13 款",
        "帮我挑两到三款",
        "不想看三款",
        "推荐两款，再挑三款",
        "他说“给我三款”",
        "Buy three units",
        "Find 3 pairs",
        "Show me 3.5 mm models",
        "Recommend 2 or 3 options",
        "Don't show me 3 options",
        "Compare the two models",
        "List 12 models",
        "Offer 3 years of warranty",
    ],
)
def test_purchase_quantity_reference_or_unclear_count_keeps_defaults(message: str) -> None:
    assert requested_candidates(message) is None


@pytest.mark.parametrize("stream", [False, True])
async def test_search_respects_exact_distinct_count_despite_conflicting_planner_and_numbers(
    shop: ShopHttp, _catalog: VirtualCatalog, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    response = await _chat(
        client,
        browser,
        "帮我选三款不同型号的扩展坞，出差笔记本，600 元以内，偏好 100W",
        stream=stream,
        shop=shop,
        plan={
            "tool": "search_products",
            "arguments": {
                "query": "扩展坞",
                "page_size": 5,
                "max_price": 600,
                "group_by_model": False,
            },
        },
    )
    payload, _ = _turn_payload(response, stream=stream)
    blocks = [b for b in _ui(payload)["blocks"] if b["type"] == "catalog"]
    items = [i for b in blocks for i in b["items"]]
    assert len(items) == len({i["product_id"] for i in items}) == 3
    assert not any(b.get("next_page_token") for b in blocks)
    assert all(i["unit_price_minor"] <= 60000 for i in items)
    planner_view = " ".join(
        str(message.content)
        for message in shop.provider.tool_messages[-1]
        if message.role == "tool"
    )
    assert all(item["sku_id"] in planner_view for item in items)


async def test_multiple_searches_share_the_limit_and_the_next_turn_does_not(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": q, "page_size": 5}}
            for q in ["音箱", "耳机"]
        ]
    )
    shop.provider.plans.append(None)
    response = await _chat(client, browser, "Show me two options for travel")
    blocks = [b for b in _ui(response.json())["blocks"] if b["type"] == "catalog"]
    items = [i for b in blocks for i in b["items"]]
    assert len(items) == len({i["category_id"] for i in items}) == 2
    response = await _chat(
        client,
        browser,
        "买三件商品，先推荐耳机",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "耳机", "page_size": 5}},
    )
    assert (
        len(next(b["items"] for b in _ui(response.json())["blocks"] if b["type"] == "catalog")) == 5
    )
