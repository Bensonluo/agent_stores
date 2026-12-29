"""Real catalog and guest HTTP, planner scripted to omit or relax a filter."""

from typing import Any

import pytest
from sqlalchemy import select

from app.commerce_provider.catalog import VirtualCatalog
from app.models.database.session import ChatSession
from app.models.schemas.commerce import (
    CartLineSelection,
    CatalogCategory,
    CatalogFilters,
    CatalogTaxonomy,
)
from app.services.commerce.budget_candidates import recommendation_budget
from app.services.commerce.catalog_constraints import (
    catalog_bundle_needs,
    constrain_search,
    existing_catalog_only,
    explicit_bundle_budget,
    explicit_price_cap,
    recover_empty_category,
    requested_category,
    retained_search_scope,
)
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    ShopHttp,
    _boot,
    _chat,
    _scope,
    _turn_payload,
    _ui,
)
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
        ("耳机", "400 元内选一副降噪耳机，拆封试听能退吗？", {"降噪": "主动降噪"}),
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
    "values, expected",
    [
        (["支持防水", "不支持防水"], {"防水": "支持防水"}),
        (["轻度防水", "深度防水", "无防水"], {}),
        (["支持防水", "未知"], {}),
    ],
)
def test_feature_noun_is_resolved_only_for_unambiguous_positive_values(values, expected) -> None:
    category = CatalogCategory.model_validate(
        {
            "category_id": "dynamic",
            "name": "背包",
            "attributes": [{"name": "防水", "allowed_values": values}],
        }
    )
    message = "找一款防水背包"
    assert constrain_search(category, message, None)[1] == expected
    if expected:
        assert requested_category(message, [category]) == category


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
        ("我想买一款手表，看看价格和库存。", "手表"),
        ("手机，看看有哪些型号、颜色和价格，暂时不下单。", "手机"),
        ("我想买手机，看看手表和手机的价格。", None),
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
    monkeypatch: pytest.MonkeyPatch,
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

        monkeypatch.setattr(shop.provider, "generate", route)
        monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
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


@pytest.mark.parametrize(
    "invalid_tail", ["再加纸巾。", "配一些饮品。", "再给我些文具。", "三件总价150元内。"]
)
def test_incomplete_bundle_scope_stays_with_the_planner(invalid_tail: str) -> None:
    categories = VirtualCatalog().taxonomy().categories
    message = "我要一个800ml玻璃保鲜盒，配一份单人份餐具，组合预算150元内。" + invalid_tail
    assert not catalog_bundle_needs(message, categories)


@pytest.mark.parametrize(
    ("message", "count"),
    [
        ("请帮我搭配一套机械键盘和鼠标，各一件，总预算500元，先看看。", 1),
        ("机械键盘、鼠标各两件，新增预算共 500 元以内。", 2),
        (
            "保留购物车现有商品。再帮我搭配一套办公键盘和鼠标各一件，新增预算共500元以内。先试算，不要加购。",
            1,
        ),
        ("机械键盘和鼠标各要2个，整车预算500元。", 2),
    ],
)
def test_shared_quantities_bind_every_requested_product(message: str, count: int) -> None:
    needs = catalog_bundle_needs(message, VirtualCatalog().taxonomy().categories)
    assert [(n.category_id, n.quantity) for n in needs] == [("keyboard", count), ("mouse", count)]
    assert explicit_bundle_budget(message) == 50000


def test_shared_quantity_uses_the_category_vocabulary() -> None:
    rows = [
        CatalogCategory(category_id=str(i), name=name)
        for i, name in enumerate(["镜筒", "遮光罩", "转接环"])
    ]
    assert [n.quantity for n in catalog_bundle_needs("镜筒、遮光罩和转接环各两件", rows)] == [
        2,
        2,
        2,
    ]
    rows.append(CatalogCategory(category_id="other", name="镜筒"))
    assert not catalog_bundle_needs("镜筒和遮光罩各一件", rows)


@pytest.mark.parametrize(
    "message",
    [
        "推荐机械键盘和鼠标各两款，总预算500元",
        "不要机械键盘和鼠标各一件，组合预算500元",
        "机械键盘或者鼠标各一件，组合预算500元",
        "机械键盘和鼠标各六件，总预算500元",
        "机械键盘和鼠标各一件，再加点别的，组合预算500元",
        "机械键盘和不存在的物品各一件，组合预算500元",
        "一件耳机，机械键盘和鼠标各一件，组合预算500元",
        "机械键盘和鼠标各一件，缺一不可，三件总价500元",
        "比较机械键盘和鼠标各一件的价格，组合预算500元",
        "未知品牌键盘和鼠标各一件，总预算500元",
    ],
)
def test_shared_quantity_does_not_invent_an_order_list(message: str) -> None:
    assert not catalog_bundle_needs(message, VirtualCatalog().taxonomy().categories)


@pytest.mark.parametrize("stream", [False, True])
async def test_paired_preview_recovers_missing_lookup(
    shop: ShopHttp, _catalog: VirtualCatalog, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.plans.extend(
        [{"tool": "search_products", "arguments": {"query": "办公套装"}}, None]
    )
    response = await _chat(
        client,
        browser,
        "帮我搭配一套办公键盘和鼠标各一件，新增预算共 500 元以内。先试算，不要加购。",
        stream=stream,
    )
    data, text = _turn_payload(response, stream=stream)
    view = _ui(data)
    assert view["stage"] == "shopping" and view["bundles"]
    assert "方案 1" in text
    for bundle in view["bundles"]:
        assert bundle["cart_preview"]["scope"] == "added"
        assert bundle["budget_minor"] == 50000 and bundle["total_minor"] <= 50000
        assert len(bundle["lines"]) == 2
        assert all(line["quantity"] == 1 for line in bundle["lines"])
        assert {line["name"].split()[-1] for line in bundle["lines"]} == {"机械键盘", "鼠标"}


@pytest.mark.parametrize(
    "label, scope, remaining",
    [
        ("新增预算共150元", "added", 5200),
        ("整车预算350元", "cart", 5300),
        ("总预算150元", "unknown", None),
    ],
)
async def test_existing_cart_keeps_literal_budget_scope_when_planner_omits_context(
    shop: ShopHttp, _catalog: VirtualCatalog, label: str, scope: str, remaining: int | None
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == _scope(browser)["session_id"])
        )
    assert owner is not None
    current = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner,
        current.purchase_id,
        [CartLineSelection(sku_id="KEY-01", quantity=1)],
        current.version,
    )
    response = await _chat(
        client,
        browser,
        f"保鲜盒和餐具各一件，{label}。帮我搭配一套，先试算，不要加购。",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "保鲜盒"}},
    )
    data = response.json()
    view = _ui(data)
    assert view["version"] == cart.version and view["stage"] == "cart"
    option = view["bundles"][0]
    preview = option["cart_preview"]
    assert option["total_minor"] == 9800
    assert preview["before_minor"] == 19900 and preview["after_minor"] == 29700
    assert preview["scope"] == scope and preview["remaining_minor"] == remaining
    if scope == "unknown":
        assert "整个购物车" in data["content"]
    else:
        context = view["shopping_context"]
        assert context["budget_minor"] == option["budget_minor"]
        assert context["fields"]["budget_scope"]["value"] == scope
        assert context["fields"]["budget"]["evidence"] == label


async def test_expanded_name_requires_provider_confirmation(
    shop: ShopHttp, _catalog: VirtualCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    queries: list[str] = []

    async def search(_owner: int, query: str, **options: Any) -> Any:
        queries.append(query)
        # The planner guessed a shelf, but the provider does not confirm the
        # shortened term. A suffix alone cannot supply a missing item.
        return _catalog.search(query="乐器" if query == "键盘" else query, **options)

    monkeypatch.setattr(shop.port, "search_products", search)
    response = await _chat(
        client,
        browser,
        "键盘和鼠标各一件，新增预算共500元。",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "机械键盘"}},
    )
    view = _ui(response.json())
    assert queries.count("键盘") == 1
    assert not view["bundles"]
    assert all(
        "机械键盘" not in item["name"]
        for block in view["blocks"]
        if block["type"] == "catalog"
        for item in block["items"]
    )


def test_current_explicit_combined_ceiling_supersedes_previous_item_ceiling() -> None:
    saved = {"fields": {"budget": {"source": "explicit"}}, "budget_minor": 4000}
    assert recommendation_budget(saved, "保鲜盒和餐具各一件，新增预算共150元。") == 15000
    assert recommendation_budget(saved, "上次订单合计150元。") == 4000
    assert recommendation_budget(saved, "新增预算100元或整车预算150元。") == 4000


async def test_explicit_bundle_scopes_recover_from_relaxed_search_and_wrong_quantity(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "保鲜盒", "group_by_model": True}},
            {"tool": "search_products", "arguments": {"query": "餐具", "group_by_model": True}},
            {
                "tool": "build_bundles",
                "arguments": {
                    "options": [
                        {"label": "incomplete", "lines": [{"sku_id": "missing", "quantity": 2}]}
                    ]
                },
            },
            None,
        ]
    )
    response = await _chat(
        shop.browsers.first,
        browser,
        "每天带饭，我要一个800ml玻璃保鲜盒，配一份单人份餐具，不加别的。两个合起来150元内，列组合方案，别执行购买。",
    )
    assert response.status_code == 200, response.text
    ui = _ui(response.json())
    assert ui["bundles"] and ui["stage"] == "shopping"
    items = {
        item["sku_id"]: item
        for block in ui["blocks"]
        if block["type"] == "catalog"
        for item in block["items"]
    }
    for option in ui["bundles"]:
        assert not option["missing"] and option["within_budget"]
        assert option["total_minor"] <= 15000 and len(option["lines"]) == 2
        assert all(line["quantity"] == 1 and line["orderable"] for line in option["lines"])
        facts = {
            items[line["sku_id"]]["category_id"]: line["attributes"] for line in option["lines"]
        }
        assert facts["food_containers"]["规格"] == "800ml"
        assert facts["food_containers"]["材质"] == "玻璃"
        assert facts["tableware"]["规格"] == "单人份"


async def test_explicit_same_category_bundle_is_built_even_when_planner_only_searches(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    browser = await _boot(shop.browsers.first)
    data = (
        await _chat(
            shop.browsers.first,
            browser,
            "民宿临时用，帮我搭一条普通毛巾加一条浴巾，两件总价不超过80。要单独列出这两件，先看看。",
            shop=shop,
            plan={
                "tool": "search_products",
                "arguments": {
                    "query": "毛巾浴巾",
                    "sort": "price_asc",
                    "attributes": {"类型": ["毛巾"]},
                    "group_by_model": False,
                },
            },
        )
    ).json()
    ui = _ui(data)
    assert ui["bundles"] and ui["stage"] == "shopping"
    for option in ui["bundles"]:
        assert option["total_minor"] <= 8000 and option["within_budget"]
        assert {line["attributes"]["类型"] for line in option["lines"]} == {"毛巾", "浴巾"}
        assert all(line["quantity"] == 1 and line["orderable"] for line in option["lines"])


async def test_explicit_positive_alternatives_exclude_other_variant_types(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    browser = await _boot(shop.browsers.first)
    data = (
        await _chat(
            shop.browsers.first,
            browser,
            "我不想带长柄雨伞坐地铁。只看折叠伞或者自动伞，100元内任意颜色。",
            shop=shop,
            plan={
                "tool": "search_products",
                "arguments": {"query": "雨具雨伞", "attributes": {"类型": ["长柄"]}},
            },
        )
    ).json()
    candidates = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
    assert candidates
    assert all(item["attributes"]["类型"] in {"折叠", "自动"} for item in candidates)
    assert all(item["unit_price_minor"] <= 10000 for item in candidates)


@pytest.mark.parametrize(
    "name,message,attrs",
    [
        (
            "打印机",
            "黑白这个条件取消，颜色不限。改看自动双面激光打印机，价格别变。",
            {"双面": "自动双面", "技术": "激光"},
        ),
        ("白板", "决定了，要带移动支架的白板，1000块以内有哪些？", {"支架": "移动支架"}),
    ],
)
async def test_compact_affirmative_modifier_is_a_provider_filter(
    shop: ShopHttp, _catalog: VirtualCatalog, name: str, message: str, attrs: dict[str, str]
) -> None:
    browser = await _boot(shop.browsers.first)
    data = (
        await _chat(
            shop.browsers.first,
            browser,
            message,
            shop=shop,
            plan={"tool": "search_products", "arguments": {"query": name, "group_by_model": True}},
        )
    ).json()
    items = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
    assert items and all(attrs.items() <= item["attributes"].items() for item in items)


def test_compact_scope_does_not_promote_soft_or_negated_needs() -> None:
    categories = VirtualCatalog().taxonomy().categories
    whiteboard = next(c for c in categories if c.name == "白板")
    for message in ("最好带移动支架的白板", "不要带移动支架的白板"):
        assert not constrain_search(whiteboard, message, None)[1]
    assert requested_category("找自动双面激光打印机和扫描仪", categories) is None
    headphones = next(c for c in categories if c.name == "耳机")
    assert not constrain_search(headphones, "我要主动降噪耳机。", None)[1]


def test_nested_category_prefers_more_verifiable_attribute_values() -> None:
    categories = VirtualCatalog().taxonomy().categories
    categories.extend(
        [
            CatalogCategory.model_validate(
                {
                    "category_id": "dynamic-glass",
                    "name": "玻璃保鲜盒",
                    "attributes": [{"name": "规格", "allowed_values": ["800ml", "1200ml"]}],
                }
            ),
            CatalogCategory.model_validate(
                {
                    "category_id": "dynamic-printer",
                    "name": "激光打印机",
                    "attributes": [{"name": "双面", "allowed_values": ["自动双面", "手动双面"]}],
                }
            ),
        ]
    )
    message = "我要一个800ml玻璃保鲜盒，配一份单人份餐具，组合预算150元内。"
    needs = catalog_bundle_needs(message, categories)
    assert len(needs) == 2 and needs[0].category_id == "food_containers"
    assert needs[0].attributes == {"规格": "800ml", "材质": "玻璃"}
    message = "颜色不限。改看自动双面激光打印机。"
    printer = requested_category(message, categories)
    assert printer and printer.category_id == "printer"
    assert constrain_search(printer, message, None)[1] == {"技术": "激光", "双面": "自动双面"}


async def test_scoped_bundle_fills_omitted_existing_category_without_mint(
    shop: ShopHttp, _catalog: VirtualCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    dynamic = CatalogCategory.model_validate(
        {
            "category_id": "dynamic-glass",
            "name": "玻璃保鲜盒",
            "attributes": [{"name": "规格", "allowed_values": ["800ml", "1200ml"]}],
        }
    )
    queries = []

    async def categories(_owner: int, *, category_ids: set[str] | None = None) -> CatalogTaxonomy:
        listing = _catalog.taxonomy()
        listing.categories.append(dynamic)
        if category_ids is not None:
            listing.categories = [c for c in listing.categories if c.category_id in category_ids]
        return listing

    async def search(_owner: int, query: str, **options: Any) -> Any:
        queries.append(query)
        return _catalog.search(query=query, **options)

    async def no_mint(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Known scoped items should not mint a new shelf")

    monkeypatch.setattr(shop.port, "catalog_categories", categories)
    monkeypatch.setattr(shop.port, "search_products", search)
    monkeypatch.setattr(shop.service, "propose_category", no_mint)
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "propose_category",
                "arguments": {
                    "name": "玻璃保鲜盒",
                    "description": "玻璃容器",
                    "domain": "home",
                    "attributes": [{"name": "规格", "values": ["800ml"]}],
                    "variant_key": "颜色",
                    "variant_values": ["黑色", "白色", "银色", "灰色"],
                    "base_price_yuan": 40,
                },
            },
            {"tool": "search_products", "arguments": {"query": "餐具", "group_by_model": True}},
            None,
        ]
    )
    response = await _chat(
        shop.browsers.first,
        browser,
        "我要一个800ml玻璃保鲜盒，配一份单人份餐具，两个合起来150元内，列组合方案。",
    )
    assert response.status_code == 200, response.text
    ui = _ui(response.json())
    assert queries.count("保鲜盒") == 1 and "玻璃保鲜盒" not in queries
    assert any(
        "existing_catalog_scope" in str(message.content)
        for batch in shop.provider.tool_messages
        for message in batch
    )
    assert ui["bundles"] and ui["stage"] == "shopping"
    for option in ui["bundles"]:
        assert not option["missing"] and option["within_budget"] and len(option["lines"]) == 2
        assert any(
            line["attributes"].get("规格") == "800ml" and line["attributes"].get("材质") == "玻璃"
            for line in option["lines"]
        )
        assert any(line["attributes"].get("规格") == "单人份" for line in option["lines"])


@pytest.mark.parametrize(
    "message,expected",
    [
        ("目录里没有就直接告诉我。", True),
        ("只查现有库存。", True),
        ("不要生成或补充商品。", True),
        ("不要新增类别。", True),
        ("如果没有符合条件的商品就如实告诉我。", True),
        ("Only check existing inventory.", True),
        ("If none match, just tell me.", True),
        ("我想找一个新的产品，看看有没有。", False),
        ("没有就给我几个相近的替代品。", False),
        ("没有就别推荐替代款。", False),
        ("只接受128GB内存，不能用多根凑。", False),
        ("请不要生成商品推荐表格。", False),
        ("没有就告诉我怎么解决。", False),
        ("先看看库存。", False),
        ("不要新增商品到购物车。", False),
        ("Do not add products to my cart.", False),
        ("Do not add new products to my shopping cart.", False),
        ("Do not add new products to the catalog.", True),
    ],
)
def test_existing_catalog_only_requires_explicit_catalog_scope(
    message: str, expected: bool
) -> None:
    assert existing_catalog_only(message) is expected


@pytest.mark.parametrize("existing", [False, True])
async def test_existing_catalog_request_never_mints_but_can_use_existing_dynamic_items(
    shop: ShopHttp, _catalog: VirtualCatalog, monkeypatch: pytest.MonkeyPatch, existing: bool
) -> None:
    from app.models.schemas.commerce_taxonomy import RegistryCategory

    if existing:
        _catalog.register_dynamic(
            RegistryCategory.model_validate(
                {
                    "category_id": "dynamic-ram-existing",
                    "name": "大容量内存条",
                    "description": "已经存在的大容量单根内存商品",
                    "domain": "electronics",
                    "provider_policy": "generated",
                    "status": "active",
                    "attributes": [{"name": "规格", "allowed_values": ["DDR4", "DDR5"]}],
                    "variant_key": "容量",
                    "variant_values": ["64GB", "128GB", "192GB", "256GB"],
                    "base_price_minor": 100000,
                }
            )
        )
    attempted = []

    async def no_mint(*_args: Any, **_kwargs: Any) -> None:
        attempted.append(True)
        raise AssertionError("Explicit existing-catalog query cannot mint")

    monkeypatch.setattr(shop.service, "propose_category", no_mint)
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "大容量内存条" if existing else "内存条",
                    "attributes": {"容量": ["128GB"]},
                    "max_price": 3000,
                    "group_by_model": True,
                },
            },
            {
                "tool": "propose_category",
                "arguments": {
                    "name": "大容量内存条",
                    "description": "尝试新增目录",
                    "domain": "electronics",
                    "attributes": [{"name": "规格", "values": ["DDR4"]}],
                    "variant_key": "容量",
                    "variant_values": ["64GB", "128GB", "192GB", "256GB"],
                    "base_price_yuan": 1000,
                },
            },
            None,
        ]
    )
    response = await _chat(
        shop.browsers.first,
        browser,
        "我要单根128GB内存条，3000元以内，不能拿几根32GB内存凑，目录里没有就直接告诉我。",
    )
    assert response.status_code == 200, response.text
    data = response.json()
    ui = _ui(data)
    candidates = [
        item for block in ui["blocks"] if block["type"] == "catalog" for item in block["items"]
    ]
    assert not attempted and ui["stage"] == "shopping" and not ui.get("approval")
    assert any(
        "existing_catalog_only" in str(message.content)
        for batch in shop.provider.tool_messages
        for message in batch
    )
    if existing:
        assert candidates
        assert all(item["category_id"] == "dynamic-ram-existing" for item in candidates)
        assert all(
            item["attributes"]["容量"] == "128GB" and item["unit_price_minor"] <= 300000
            for item in candidates
        )
    else:
        assert not candidates and any(
            hint in data["content"] for hint in ("没有找到匹配商品", "未返回符合")
        )


async def test_physical_unit_conversion_filters_published_catalog_and_avoids_wrong_nested_shelf(
    shop: ShopHttp, _catalog: VirtualCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    dynamic = CatalogCategory.model_validate(
        {
            "category_id": "dynamic-glass",
            "name": "玻璃保鲜盒",
            "attributes": [{"name": "容量", "allowed_values": ["0.8L", "1.5L", "300ml"]}],
        }
    )

    async def taxonomy(_owner: int, *, category_ids: set[str] | None = None) -> CatalogTaxonomy:
        listing = _catalog.taxonomy()
        listing.categories.append(dynamic)
        if category_ids is not None:
            listing.categories = [c for c in listing.categories if c.category_id in category_ids]
        return listing

    monkeypatch.setattr(shop.port, "catalog_categories", taxonomy)
    browser = await _boot(shop.browsers.first)
    data = (
        await _chat(
            shop.browsers.first,
            browser,
            "想买0.8升大小的玻璃保鲜盒，别拿1.5升的来。一个100元以内，你们有吗？",
            shop=shop,
            plan={
                "tool": "search_products",
                "arguments": {
                    "query": "玻璃保鲜盒",
                    "attributes": {"规格": ["300ml"]},
                    "group_by_model": True,
                },
            },
        )
    ).json()
    rows = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
    assert rows
    assert all(item["category_id"] == "food_containers" for item in rows)
    assert all(
        item["attributes"]["规格"] == "800ml" and item["attributes"]["材质"] == "玻璃"
        for item in rows
    )
    assert all(item["unit_price_minor"] <= 10000 for item in rows)


@pytest.mark.parametrize(
    "axis,values,phrase,expected",
    [
        ("容量", ["0.8L", "1.5L"], "0.8升大小的", {"容量": "0.8L"}),
        ("容量", ["800ml", "300ml"], "0.8升大小的", {"容量": "800ml"}),
        ("Volume", ["800mL", "1.5L"], "0.8L", {"Volume": "800mL"}),
        ("长度", ["2米", "1米"], "200cm大小的", {"长度": "2米"}),
        ("长度", ["2000mm", "3000mm"], "2米大小的", {"长度": "2000mm"}),
        ("净重", ["800g", "1200g"], "0.8kg大小的", {"净重": "800g"}),
        ("规格", ["4G", "5G"], "4克大小的", {}),
        ("型号", ["2M", "3M"], "200cm大小的", {}),
        ("容量", ["128GB", "64GB"], "128克大小的", {}),
        ("容量", ["800ml", "300ml"], "0.8001升大小的", {}),
    ],
)
def test_measurements_use_exact_dimensioned_catalog_equivalence(
    axis: str, values: list[str], phrase: str, expected: dict[str, str]
) -> None:
    category = CatalogCategory.model_validate(
        {
            "category_id": "dynamic",
            "name": "示例",
            "attributes": [{"name": axis, "allowed_values": values}],
        }
    )
    message = f"改看{phrase}示例，100元以内。"
    filters, attrs = constrain_search(category, message, None)
    assert attrs == expected
    assert filters and filters.max_price_minor == 10000


def test_measurements_respect_explicit_soft_preferences_and_negation() -> None:
    category = next(c for c in VirtualCatalog().taxonomy().categories if c.name == "保鲜盒")
    assert not constrain_search(category, "最好0.8升大小的保鲜盒，1.5升也行。", None)[1]
    assert not constrain_search(category, "不要0.8升大小的保鲜盒。", None)[1]


def test_storage_generation_codes_do_not_become_physical_measurement_aliases() -> None:
    category = CatalogCategory.model_validate(
        {
            "category_id": "dynamic",
            "name": "示例",
            "attributes": [
                {"name": "重量", "allowed_values": ["128g", "64g"]},
                {"name": "存储", "allowed_values": ["128G", "64G"]},
            ],
        }
    )
    assert constrain_search(category, "找128G示例，100元内。", None)[1] == {"存储": "128G"}
    assert constrain_search(category, "改看128克大小的示例，100元内。", None)[1] == {"重量": "128g"}


async def test_positive_subtype_and_layer_number_survive_relaxed_search(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    browser = await _boot(shop.browsers.first)
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "纸品湿巾",
                    "attributes": {"类型": ["卷纸"], "层数": ["4层"]},
                },
            },
            {"tool": "search_products", "arguments": {"query": "纸品湿巾", "group_by_model": True}},
            None,
        ]
    )
    first = (
        await _chat(
            shop.browsers.first,
            browser,
            "需要四层的卷纸，100元以内。不接受抽纸、厨房纸或三层卷纸，如果不存在就告诉我。",
        )
    ).json()
    initial = _ui(first)
    assert not any(block["items"] for block in initial["blocks"] if block["type"] == "catalog")
    assert initial["stage"] == "shopping" and not initial["bundles"]
    second = (
        await _chat(
            shop.browsers.first,
            browser,
            "那我接受三层卷纸好了，别的条件不变。",
            shop=shop,
            plan={
                "tool": "search_products",
                "arguments": {"query": "纸品湿巾", "group_by_model": True},
            },
        )
    ).json()
    candidates = next(
        block["items"] for block in _ui(second)["blocks"] if block["type"] == "catalog"
    )
    assert candidates
    assert all(
        item["attributes"]["类型"] == "卷纸" and item["attributes"]["层数"] == "3层"
        for item in candidates
    )
    assert all(item["unit_price_minor"] <= 10000 for item in candidates)


async def test_explicit_retained_axes_and_original_requirements_override_incomplete_reselection(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    browser = await _boot(shop.browsers.first)
    turns = [
        ("我在找28厘米铁锅，400元以内，帮我挑两款看看。", "铁锅"),
        ("材质换成不粘的，尺寸和预算都不改。", "不粘"),
        ("想了下，还是铁锅好，回到原来的要求。", "铁锅"),
    ]
    for message, material in turns:
        data = (
            await _chat(
                shop.browsers.first,
                browser,
                message,
                shop=shop,
                plan={
                    "tool": "search_products",
                    "arguments": {
                        "query": "锅具",
                        "attributes": {
                            "尺寸": ["30cm"],
                            "材质": ["铁锅" if material == "不粘" else "不粘"],
                        },
                        "max_price": 1000,
                        "group_by_model": True,
                    },
                },
            )
        ).json()
        items = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
        assert items
        assert all(
            item["attributes"]["尺寸"] == "28cm" and item["attributes"]["材质"] == material
            for item in items
        )
        assert all(item["unit_price_minor"] <= 40000 for item in items)


def test_retained_constraints_stop_at_a_different_product_or_unrelated_turn() -> None:
    categories = VirtualCatalog().taxonomy().categories
    original = "我在找28厘米铁锅，400元以内，帮我挑两款看看。"
    revision = "材质换成不粘的，尺寸和预算都不改。"
    for detour in ("请给我找一台手机。", "今天天气真好。"):
        result = retained_search_scope(revision, categories, [original, detour])
        assert not result or result[0].name != "锅具"
    assert retained_search_scope("我要找智能手机。", categories, [original]) is None


async def test_explicit_letter_size_and_material_revision_survive_wrong_planner_filters(
    shop: ShopHttp, _catalog: VirtualCatalog
) -> None:
    browser = await _boot(shop.browsers.first)
    turns = [
        ("给狗买橡胶材质的宠物玩具，M号就行，一个40块以内。", "M"),
        ("我刚确认尺码弄错了，需要L号。还是橡胶材质，最多40。", "L"),
    ]
    for message, size in turns:
        data = (
            await _chat(
                shop.browsers.first,
                browser,
                message,
                shop=shop,
                plan={
                    "tool": "search_products",
                    "arguments": {
                        "query": "宠物玩具",
                        "attributes": {"尺码": ["S"], "材质": ["毛绒"]},
                        "max_price": 200,
                    },
                },
            )
        ).json()
        items = next(block["items"] for block in _ui(data)["blocks"] if block["type"] == "catalog")
        assert items
        assert all(
            item["attributes"]["尺码"] == size and item["attributes"]["材质"] == "橡胶"
            for item in items
        )
        assert all(item["unit_price_minor"] <= 4000 for item in items)


def test_letter_size_requires_local_scope_and_explicit_classifier() -> None:
    categories = VirtualCatalog().taxonomy().categories
    category = next(c for c in categories if c.name == "宠物玩具")
    original = "给狗买橡胶材质的宠物玩具，M号就行，一个40块以内。"
    assert not constrain_search(category, "M", None)[1]
    assert retained_search_scope("L号", categories, [original]) is None
    assert (
        "尺码"
        not in constrain_search(category, "给狗买橡胶材质的宠物玩具，给我买双鞋，M号就行。", None)[
            1
        ]
    )
    assert (
        "尺码"
        not in constrain_search(category, "给狗买橡胶材质的宠物玩具，M号或者L号都可以。", None)[1]
    )
    revision = "我刚确认尺码弄错了，需要L号。还是橡胶材质，最多40。"
    assert not retained_search_scope(revision, categories, [original, "给我找一部手机。"])


def test_resolved_provider_category_binds_only_complete_independent_axis_lists() -> None:
    category = CatalogCategory.model_validate(
        {
            "category_id": "dynamic",
            "name": "创意挂件",
            "attributes": [
                {"name": "工艺", "allowed_values": ["拉丝", "烤漆"]},
                {"name": "尺寸", "allowed_values": ["S", "M", "L"]},
                {"name": "代号", "allowed_values": ["S", "M", "L"]},
            ],
        }
    )
    for message in (
        "推荐拉丝工艺、L号的款式。",
        "请推荐两款拉丝工艺、L号的款式。",
        "我给同事选挂件，推荐工艺为拉丝、L号的产品。查一下最近订单，能退货吗？",
        "帮我找挂件，拉丝工艺，尺寸L。每件不超过90元。",
    ):
        filters, attrs = constrain_search(category, message, None)
        assert attrs == {"工艺": "拉丝", "尺寸": "L"}
        assert filters and filters.attributes == {"工艺": ["拉丝"], "尺寸": ["L"]}
    for message in (
        "推荐拉丝工艺、L的款式。",
        "我给同事选帽子，推荐拉丝工艺、L号的款式。",
        "选挂件，买双鞋，推荐拉丝工艺、L号的款式。",
        "选挂件，推荐拉丝工艺、L号或者M号的款式。",
        "选挂件，推荐拉丝工艺、L号的款式，尺寸不限。",
        "选挂件，推荐拉丝工艺、L号的款式，M号也可以。",
        "选挂件，推荐拉丝工艺、L号的款式，改为M号。",
        "帮我选挂件，最好拉丝工艺、L号的款式。",
        "帮我选挂件，不要拉丝工艺、L号的款式。",
        "帮我选挂件，拉丝工艺、L号、S号的款式。",
    ):
        assert not constrain_search(category, message, None)[1], message
    other_size = category.attributes[1].model_copy(update={"name": "尺码"})
    category.attributes.append(other_size)
    assert not constrain_search(category, "推荐拉丝工艺、L号的款式。", None)[1]
    english = CatalogCategory.model_validate(
        {
            "category_id": "another",
            "name": "Travel accessories",
            "attributes": [
                {"name": "finish", "allowed_values": ["satin", "matte"]},
                {"name": "size", "allowed_values": ["M", "L"]},
            ],
        }
    )
    assert constrain_search(english, "Recommend two options with matte finish and size M.", None)[
        1
    ] == {
        "finish": "matte",
        "size": "M",
    }


def test_empty_search_needs_a_unique_catalog_head_and_grounded_qualifiers() -> None:
    category = CatalogCategory.model_validate(
        {
            "category_id": "dynamic",
            "name": "创意挂件",
            "attributes": [
                {"name": "工艺", "allowed_values": ["拉丝", "烤漆"]},
                {"name": "尺寸", "allowed_values": ["S", "M", "L"]},
            ],
        }
    )
    message = "我给同事选挂件，推荐拉丝工艺、L号的款式。查一下最近订单，能退货吗？"
    for query in ("同事挂件", "同事 创意挂件", "拉丝挂件", "挂件"):
        assert recover_empty_category(message, query, [category]) == category
    for query in ("其他挂件", "品牌 挂件", "A123 挂件", "L99 创意挂件", "鞋", ""):
        assert recover_empty_category(message, query, [category]) is None
    for invalid in (
        "推荐拉丝工艺、L号的款式。",
        "不要选挂件，推荐拉丝工艺、L号的款式。",
        "选挂件，最好拉丝工艺、L号的款式。",
        "选挂件，推荐拉丝工艺、L号或M号的款式。",
        "选挂件，推荐拉丝工艺、L号的款式，再买一双鞋。",
        "选挂件，推荐拉丝工艺。",
        "选A123挂件，推荐拉丝工艺、L号的款式。",
        "选挂件，推荐拉丝工艺、L号的款式，品牌指定北辰。",
    ):
        assert recover_empty_category(invalid, "挂件", [category]) is None
    for other_name in ("挂件", "旅行挂件"):
        other = category.model_copy(update={"name": other_name, "category_id": "second"})
        assert recover_empty_category(message, "同事挂件", [category, other]) is None


async def test_failed_free_text_search_retries_once_with_grounded_filters(
    shop: ShopHttp, _catalog: VirtualCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, CatalogFilters | None]] = []

    async def search(_owner: int, query: str, **options: Any) -> Any:
        calls.append((query, options.get("filters")))
        return _catalog.search(query=query, **options)

    monkeypatch.setattr(shop.port, "search_products", search)
    client = shop.browsers.first
    browser = await _boot(client)
    data = (
        await _chat(
            client,
            browser,
            "我给狗狗选玩具，推荐橡胶材质、M号的款式，每个不超过40元。",
            shop=shop,
            plan={
                "tool": "search_products",
                "arguments": {
                    "query": "狗狗玩具",
                    "min_price": 10,
                    "attributes": {"品牌": ["恒锐"]},
                },
            },
        )
    ).json()
    assert [query for query, _ in calls] == ["狗狗玩具", "宠物玩具"]
    filters = calls[-1][1]
    assert filters and filters.min_price_minor == 1000 and filters.max_price_minor == 4000
    assert filters.attributes == {"品牌": ["恒锐"], "材质": ["橡胶"], "尺码": ["M"]}
    items = [i for b in _ui(data)["blocks"] if b["type"] == "catalog" for i in b["items"]]
    assert items and all(
        item["category_id"] == "pet_toys"
        and item["attributes"]["品牌"] == "恒锐"
        and item["attributes"]["材质"] == "橡胶"
        and item["attributes"]["尺码"] == "M"
        and 1000 <= item["unit_price_minor"] <= 4000
        for item in items
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("query", ["宠物玩具", "狗狗玩具"])
async def test_mixed_read_queries_do_not_drop_implicit_target_specifications(
    shop: ShopHttp,
    _catalog: VirtualCatalog,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    query: str,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    message = (
        "我给狗狗选玩具，推荐橡胶材质、M号的款式，每个不超过40元。查一下最近订单，拆封还能退吗？"
    )

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content='{"route":"mixed","confidence":0.98,"policy_question":"拆封还能退吗？"}',
            model="test",
        )

    async def answer(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "商品需保持完好。", []

    monkeypatch.setattr(shop.provider, "generate", route)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", answer)
    filters = CatalogFilters(attributes={"材质": ["毛绒"], "尺码": ["S"]})
    mismatch = _catalog.search(query="宠物玩具", filters=filters).items[0]
    detail_reads: list[str] = []

    async def fetch_detail(_owner: int, sku_id: str) -> Any:
        detail_reads.append(sku_id)
        return mismatch

    monkeypatch.setattr(shop.port, "get_product", fetch_detail)
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": query,
                    "attributes": {"材质": ["毛绒"], "尺码": ["S"]},
                    "max_price": 100,
                },
            },
            {"tool": "search_products", "arguments": {"query": query, "group_by_model": True}},
            {"tool": "get_product", "arguments": {"sku_id": mismatch.sku_id}},
            None,
        ]
    )
    payload, text = _turn_payload(
        await _chat(client, browser, message, stream=stream), stream=stream
    )
    items = [
        item
        for block in _ui(payload)["blocks"]
        if block["type"] == "catalog"
        for item in block["items"]
    ]
    assert "当前没有订单" in text and "商品需保持完好" in text
    assert detail_reads == [mismatch.sku_id] and mismatch.sku_id not in text
    assert items
    assert all(
        i["attributes"]["材质"] == "橡胶"
        and i["attributes"]["尺码"] == "M"
        and i["unit_price_minor"] <= 4000
        for i in items
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_price_recovery_keeps_over_budget_cards_private(
    shop: ShopHttp, _catalog: VirtualCatalog, stream: bool
):
    client = shop.browsers.first
    browser = await _boot(client)
    response = await _chat(
        client,
        browser,
        "预算1元，帮我找台显示器。",
        shop=shop,
        stream=stream,
        plan={"tool": "search_products", "arguments": {"query": "显示器", "max_price": 1}},
    )
    data, content = _turn_payload(response, stream=stream)
    assert "更高价的现货" in content and "SKU-" not in content
    assert not any(b.get("items") for b in _ui(data)["blocks"])
