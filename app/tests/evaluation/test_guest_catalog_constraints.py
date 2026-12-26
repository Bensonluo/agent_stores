"""Real catalog and guest HTTP, planner scripted to omit or relax a filter."""

from typing import Any

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.models.schemas.commerce import CatalogCategory, CatalogFilters, CatalogTaxonomy
from app.services.commerce.catalog_constraints import (
    constrain_search,
    explicit_price_cap,
    requested_category,
)
from app.tests.evaluation.test_guest_commerce_flow import ShopHttp, _boot, _chat, _ui
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.fixture
def _catalog(shop: ShopHttp, monkeypatch: pytest.MonkeyPatch) -> VirtualCatalog:
    provider = VirtualCatalog()

    async def search(_owner: int, query: str, **options: Any) -> Any:
        return provider.search(query=query, **options)

    async def taxonomy(_owner: int, *, category_ids: set[str] | None = None) -> CatalogTaxonomy:
        listing = provider.taxonomy()
        if category_ids is not None:
            listing.categories = [c for c in listing.categories if c.category_id in category_ids]
        return listing

    monkeypatch.setattr(shop.port, "catalog_categories", taxonomy)
    monkeypatch.setattr(shop.port, "search_products", search)
    return provider


@pytest.mark.parametrize(
    "query, message, expected",
    [
        ("音箱", "找两款 700 元内的蓝牙音箱。", {"连接": "蓝牙"}),
        ("音箱", "有 500 以内的蓝牙音箱吗？", {"连接": "蓝牙"}),
        ("水具杯壶", "200 元内有什么保温杯？", {"类型": "保温杯"}),
        ("露营装备", "我们住一个帐篷，双人的，价格别太高。", {"规格": "双人", "类型": "帐篷"}),
        (
            "显示器",
            "Find a monitor under 1500 yuan. I need both 4K and an IPS panel. A dark frame would be nice.",
            {"分辨率": "4K", "面板": "IPS"},
        ),
        ("monitor", "I need 4K and IPS. Black would be nice.", {"分辨率": "4K", "面板": "IPS"}),
    ],
)
async def test_broad_search_intersects_catalog_before_selecting_models(
    shop: ShopHttp, _catalog: VirtualCatalog, query: str, message: str, expected: dict[str, str]
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    response = await _chat(
        client,
        browser,
        message,
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": query, "group_by_model": True}},
    )
    assert response.status_code == 200
    data = response.json()
    items = next(b["items"] for b in _ui(data)["blocks"] if b["type"] == "catalog")
    assert len({i["product_id"] for i in items}) >= 2
    planner = " ".join(str(t.content) for t in shop.provider.tool_messages[-1] if t.role == "tool")
    for item in items:
        assert item["sku_id"] in planner and item["sku_id"] in data["content"]
        assert expected.items() <= item["attributes"].items()
        if cap := explicit_price_cap(message):
            assert item["unit_price_minor"] <= cap


@pytest.mark.parametrize(
    "query, message, expected",
    [
        ("笔记本电脑", "1000 元以内找一台电脑。", "预算"),
        ("跑步鞋", "只要 48 码，没有就不推荐。", "48"),
    ],
)
async def test_relaxed_retry_cannot_resurface_ineligible_items(
    shop: ShopHttp, _catalog: VirtualCatalog, query: str, message: str, expected: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": query, "max_price": 1}},
            {"tool": "search_products", "arguments": {"query": query, "group_by_model": True}},
            None,
        ]
    )
    data = (await _chat(client, browser, message)).json()
    assert expected in data["content"]
    assert "SKU-" not in data["content"]
    assert not any(b["items"] for b in _ui(data)["blocks"] if b["type"] == "catalog")


async def test_missing_measurements_do_not_become_price_only_advice(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    data = (
        await _chat(
            client,
            browser,
            "找几款电视，想看实测结果，能证明吗？",
            shop=shop,
            plan={"tool": "search_products", "arguments": {"query": "电视"}},
        )
    ).json()
    assert "未提供" in data["content"] and "实测" in data["content"] and "SKU-" in data["content"]


@pytest.mark.parametrize(
    "message",
    [
        "I need winter or summer and long",
        "最好长款，而且也可以短款",
        "不要短款，最好大号",
        "只要大号或小号",
    ],
)
def test_do_not_convert_hedges_or_choices_to_hard_filters(message: str) -> None:
    category = CatalogCategory.model_validate(
        {
            "category_id": "demo",
            "name": "示例",
            "attributes": [
                {"name": "长度", "allowed_values": ["长款", "短款", "long"]},
                {"name": "规格", "allowed_values": ["大号", "小号", "winter", "summer"]},
            ],
        }
    )
    assert constrain_search(category, message, None) == (None, {})


def test_dynamic_category_filters_come_from_its_own_vocabulary() -> None:
    category = CatalogCategory.model_validate(
        {
            "category_id": "dynamic",
            "name": "现制",
            "attributes": [
                {"name": "材质", "allowed_values": ["榉木", "松木"]},
                {"name": "风格", "allowed_values": ["木色", "深灰"]},
                {"name": "代号", "allowed_values": ["001", "002"]},
            ],
        }
    )
    filters = CatalogFilters(max_price_minor=30000)
    applied, attrs = constrain_search(category, "只要 003 号，必须榉木和深灰", filters)
    assert attrs == {"材质": "榉木", "风格": "深灰", "代号": "003"}
    assert applied and applied.max_price_minor == 30000 and not filters.attributes


@pytest.mark.parametrize(
    "message",
    [
        "32 英寸以下",
        "最多 4 个",
        "300 元以内或 350 元以内",
        "under 6 hours",
        "300 元以内不对，预算还可以增加",
    ],
)
def test_price_fallback_needs_a_single_clear_currency_limit(message: str) -> None:
    assert explicit_price_cap(message) is None


async def test_empty_target_cannot_drift_to_neighbouring_shelf(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": query}}
            for query in ["笔记本电脑", "笔记本", "文具"]
        ]
    )
    shop.provider.plans.append(None)
    data = (
        await _chat(client, browser, "1000 元以内找一台适合上网课的笔记本电脑，超出预算的不显示。")
    ).json()
    assert "预算" in data["content"] and "SKU-" not in data["content"]
    assert not any(b["items"] for b in _ui(data)["blocks"] if b["type"] == "catalog")
    assert all(
        "文具" not in str(t.content) for t in shop.provider.tool_messages[-1] if t.role == "tool"
    )


@pytest.mark.parametrize(
    "message,expected",
    [
        ("帮我选一款智能手表", "智能手表"),
        ("500 元内找一个耐用的手表", "手表"),
        ("我想买手机和手表", None),
        ("比较手表与智能手表", None),
        ("推荐手表，搭配一块备用表带", None),
        ("帮我找手机的配件", None),
        ("挑一款手机保护套", None),
        ("不买手机", None),
        ("手机已经买了", None),
        ("我想把手机换成手表", None),
        ("我有手机，给我推荐备用电池", None),
        ("别给我选手机", None),
        ("找个手机或者手表", None),
        ("Find a watch", "watch"),
        ("Find a watch strap", None),
        ("比较两个不同款式，先看看手表", None),
    ],
)
def test_one_whole_catalog_target_or_leave_scope_open(message: str, expected: str | None) -> None:
    categories = [
        CatalogCategory(category_id=str(i), name=name)
        for i, name in enumerate(["手机", "手表", "智能手表", "watch"])
    ]
    result = requested_category(message, categories)
    assert (result.name if result else None) == expected


@pytest.mark.parametrize(
    "query, message, expected_category, expected_attributes",
    [
        ("耳机", "有 500 以内的蓝牙音箱吗？", "音箱", {"连接": "蓝牙"}),
        ("饮品", "200 元内有什么保温杯？", "水具杯壶", {"类型": "保温杯"}),
        ("五金工具", "找两款 1500 元内的4K 显示器", "显示器", {"分辨率": "4K"}),
    ],
)
async def test_catalog_vocabulary_recovers_the_exact_requested_shelf(
    shop: ShopHttp,
    _catalog: VirtualCatalog,
    query: str,
    message: str,
    expected_category: str,
    expected_attributes: dict[str, str],
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    # Planner selected the wrong query. The visitor's direct target binds the
    # provider search and returned card to the same authoritative shelf.
    response = await _chat(
        client,
        browser,
        message,
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": query}},
    )
    data = response.json()
    items = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
    category = next(c for c in _catalog.taxonomy().categories if c.name == expected_category)
    assert items and all(i["category_id"] == category.category_id for i in items)
    assert all(expected_attributes.items() <= i["attributes"].items() for i in items)


def test_exact_type_must_be_unique_and_cannot_be_an_incidental_attribute() -> None:
    first = CatalogCategory.model_validate(
        {
            "category_id": "first",
            "name": "园艺设备",
            "attributes": [
                {"name": "类型", "allowed_values": ["喷灌器", "水管"]},
                {"name": "颜色", "allowed_values": ["湖蓝"]},
            ],
        }
    )
    second = CatalogCategory.model_validate(
        {
            "category_id": "second",
            "name": "工程设备",
            "attributes": [{"name": "类型", "allowed_values": ["水管"]}],
        }
    )
    assert requested_category("给我找一款喷灌器", [first, second]) == first
    assert requested_category("推荐一个湖蓝", [first, second]) is None
    assert requested_category("有什么水管吗", [first, second]) is None
    assert requested_category("帮我找喷灌器的配件", [first, second]) is None
    exact = CatalogCategory(category_id="exact", name="喷灌器")
    assert requested_category("找一款喷灌器", [first, second, exact]) == exact


@pytest.mark.parametrize(
    "message, expected",
    [
        ("刚才的预算改成 320，重新挑。", 32000),
        ("Budget is now 320 CNY. Find new options.", 32000),
        ("预算调到 320 元，重新选。", 32000),
        ("预算改成 3200毫升", None),
        ("价格上限改成 30，或者再便宜些", None),
        ("预算改成 320，单件 200 元以内", None),
    ],
)
def test_revised_budget_literal_has_a_bounded_amount(message: str, expected: int | None) -> None:
    assert explicit_price_cap(message) == expected


async def test_price_sorted_budget_reselection_groups_models(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    # Test across turns: the initial catalog was much broader and the planner
    # forgets to pass the new price filter and sends raw SKU grouping.
    initial = await _chat(
        client,
        browser,
        "找几款 800 元以内的机械键盘。",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "机械键盘"}},
    )
    assert initial.status_code == 200
    revised = await _chat(
        client,
        browser,
        "刚才的预算改成 320，重新挑。",
        shop=shop,
        plan={
            "tool": "search_products",
            "arguments": {
                "query": "机械键盘",
                "sort": "price_asc",
                "group_by_model": False,
            },
        },
    )
    assert revised.status_code == 200
    page = next(block for block in _ui(revised.json())["blocks"] if block["type"] == "catalog")
    items = page["items"]
    assert len(items) >= 2
    assert len({item["product_id"] for item in items}) == len(items)
    prices = [item["unit_price_minor"] for item in items]
    assert prices == sorted(prices) and max(prices) <= 32000


@pytest.mark.parametrize(
    "query, message, expected_category, expected_type, cap",
    [
        (
            "相机摄影",
            "帮我找微单相机，7000 以内，必须支持 7 天无理由退货。一般退货政策也请一起讲下。",
            "相机摄影",
            "微单",
            7000,
        ),
        (
            "箱包",
            "运动用的双肩包，500 元以内，给我看看。",
            "箱包",
            "双肩包",
            500,
        ),
        (
            "露营装备",
            "找个帐篷装备，1500 以内，保修政策是什么？",
            "露营装备",
            "帐篷",
            1500,
        ),
    ],
)
async def test_scoped_subtype_survives_auxiliary_clauses(
    shop: ShopHttp,
    _catalog: VirtualCatalog,
    query: str,
    message: str,
    expected_category: str,
    expected_type: str,
    cap: int,
) -> None:
    from app.services.llm.base import LLMResponse

    client = shop.browsers.first
    browser = await _boot(client)
    if "退货政策" in message or "保修政策" in message:
        # Preserve the actual mixed route and its policy response. The planner
        # forgets subtype and price filters, and the server must recover them.
        async def route(*_args: Any, **_kwargs: Any) -> LLMResponse:
            import json

            return LLMResponse(
                content=json.dumps(
                    {
                        "route": "mixed",
                        "confidence": 0.99,
                        "policy_question": "保修政策是什么？"
                        if "保修政策" in message
                        else "必须支持 7 天无理由退货。",
                        "policy_relation": "required" if "必须支持" in message else "general",
                    },
                    ensure_ascii=False,
                ),
                model="test",
            )

        async def policy(*_args: Any, **_kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
            return "当前有明确的演示政策。", [
                {"source_type": "faq", "faq_id": "returns", "excerpt": "当前有明确的演示政策。"},
            ]

        shop.provider.generate = route
        shop.browsers.case.chat.answer_policy_question = policy
    response = await _chat(
        client,
        browser,
        message,
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": query, "group_by_model": True}},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    items = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
    category = next(c for c in _catalog.taxonomy().categories if c.name == expected_category)
    assert items and all(i["category_id"] == category.category_id for i in items)
    assert all(i["attributes"]["类型"] == expected_type for i in items)
    assert max(i["unit_price_minor"] for i in items) <= cap * 100
    if "政策" in message:
        assert "当前有明确的演示政策" in data["content"]


def test_compound_shopping_scope_is_not_treated_as_a_disposable_clause() -> None:
    categories = VirtualCatalog().taxonomy().categories
    multi = "帮我找微单相机，7000 以内，再给我推荐镜头，说明退货政策。"
    assert requested_category(multi, categories) is None
    assert explicit_price_cap("7000 以内") is None
    # A standalone item remains an open question unless the visitor requests
    # browsing. A known product and its accessories are different goals.
    assert requested_category("运动用的双肩包，500 元以内", categories) is None
    assert requested_category("帮我找双肩包配件，500 元以内，说明退货政策。", categories) is None
