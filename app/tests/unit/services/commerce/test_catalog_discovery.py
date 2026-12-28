"""Provider-owned catalog discovery across ports, tools and the Agent loop.

Contract:
- Both provider modes answer one typed ``catalog_categories`` method with the
  same taxonomy schema; the external wire follows the documented contract and
  undecodable payloads stay unknown outcomes, never local guesses.
- ``discover_catalog`` is a read-only Agent tool: structured category facts
  for the model, no staged purchase view, no purchase session created.
- Open-language needs stay LLM-owned: scripted model decisions pick standard
  category names from the discovered taxonomy and recover from empty results.
  No lexical alias table exists in the semantic layer.
"""

from __future__ import annotations

import json
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, cast
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.commerce_provider.api import create_app
from app.commerce_provider.settings import CommerceProviderSettings
from app.models.database.base import Base
from app.models.database.commerce import (
    MockCommerceObject,
    MockCommerceReceipt,
    PurchaseSession,
)
from app.models.database.user import User
from app.models.schemas.commerce import CatalogBlock, CatalogItem, CatalogTaxonomy, CommerceView
from app.services.agent.service import AgentService
from app.services.commerce.conversation import COMMERCE_PROMPT, describe
from app.services.commerce.external_port import ExternalCommercePort
from app.services.commerce.graph_service import CommerceGraphService
from app.services.commerce.mock_port import CATALOG, MockCommercePort
from app.services.commerce.port import ProviderRejected, ProviderUnknown
from app.services.commerce.service import PurchaseService
from app.services.commerce.tools import (
    CATALOG_DATA_TAGS,
    GRAPH_DATA_TAGS,
    create_commerce_tools,
)
from app.services.dialogue.tools import ToolResult
from app.services.graph.base import GraphEntity, GraphRelation, GraphSearchResult
from app.services.llm.base import LLMMessage, LLMResponse

RequirementReview = Callable[[CommerceView, dict[str, Any]], Awaitable[CommerceView]]

BASE_URL = "http://commerce.internal:8000"
TOKEN = "internal-secret"

TAXONOMY_JSON = {
    "categories": [
        {
            "category_id": "mouse-ergonomic",
            "name": "人体工学鼠标",
            "description": "模拟商品：垂直握持、可调 dpi；用于演示购物流程。",
            "attributes": [
                {"name": "grip", "allowed_values": ["右手型", "左手型", "中型", "大型", "紧凑型"]}
            ],
        },
        {
            "category_id": "keyboard-mechanical",
            "name": "机械键盘",
            "description": "模拟商品：有线连接、可热插拔轴体；用于演示购物流程。",
            "attributes": [
                {"name": "layout", "allowed_values": ["68键", "87键", "98键", "104键", "双模87键"]}
            ],
        },
    ]
}


class ScriptedPlanner:
    """Explicit model decisions; production maps needs with the LLM itself."""

    def __init__(self, script: list[tuple[str, dict[str, Any]] | None]) -> None:
        self.script = list(script)
        self.seen_tools: list[list[str]] = []

    async def generate_with_tools(
        self, messages: list[LLMMessage], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        self.seen_tools.append([tool["function"]["name"] for tool in tools])
        step = self.script.pop(0) if self.script else None
        if step is None:
            return LLMResponse(content="已按标准类目为您找到候选。", model="test")
        tool, arguments = step
        return LLMResponse(
            content="",
            model="test",
            tool_calls=[
                {
                    "id": str(uuid4()),
                    "name": "commerce_" + tool,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                }
            ],
        )


class RecordingGraphClient:
    def __init__(self) -> None:
        self.entities: list[GraphEntity] = []
        self.relations: list[GraphRelation] = []

    async def add_entities(self, entities: list[GraphEntity]) -> list[str]:
        self.entities.extend(entities)
        return [entity.id for entity in entities]

    async def add_relations(self, relations: list[GraphRelation]) -> list[str]:
        self.relations.extend(relations)
        return [relation.id for relation in relations]

    async def replace_commerce_projection(
        self, entities: list[GraphEntity], relations: list[GraphRelation]
    ) -> dict[str, int]:
        self.entities = list(entities)
        self.relations = list(relations)
        return {"entities": len(entities), "relations": len(relations)}

    async def search_entities_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        entity_types: list[str] | None = None,
    ) -> list[GraphSearchResult]:
        del query_embedding
        matches = [
            entity
            for entity in self.entities
            if entity.type in (entity_types or [entity.type])
            and (
                entity.type == "CommerceUseCase"
                or "音箱" in str(entity.properties.get("provider_name", ""))
            )
        ]
        matches.sort(key=lambda entity: entity.type != "CommerceUseCase")
        return [
            GraphSearchResult(
                content=entity.description or entity.name,
                entities=[entity],
                relations=[],
                score=0.9,
                source_type="graph_embedding",
            )
            for entity in matches[:top_k]
        ]

    async def execute_cypher(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        del query
        parameters = params or {}
        if "use_case_id" in parameters:
            use_case = next(
                entity for entity in self.entities if entity.id == parameters["use_case_id"]
            )
            category_ids = [
                relation.source_entity_id
                for relation in self.relations
                if relation.target_entity_id == use_case.id
            ]
            return [
                {
                    "use_case_name": use_case.properties["use_case_name"],
                    "use_case_description": use_case.description,
                    "category_id": category_id,
                }
                for category_id in category_ids
            ]

        entity = next(entity for entity in self.entities if entity.id == parameters["category_id"])
        attribute_entities = [
            other
            for other in self.entities
            if other.type == "CommerceAttribute"
            and other.properties["category_id"] == entity.properties["category_id"]
        ]
        rows = [
            {
                "name": entity.properties["provider_name"],
                "category_id": entity.properties["category_id"],
                "description": entity.description,
                "attribute_name": attribute.properties["attribute_name"],
                "allowed_values": attribute.properties["allowed_values"],
            }
            for attribute in attribute_entities
        ]
        return rows or [
            {
                "name": entity.properties["provider_name"],
                "category_id": entity.properties["category_id"],
                "description": entity.description,
                "attribute_name": None,
                "allowed_values": None,
            }
        ]


class StaticEmbeddings:
    async def embed_single(self, text: str) -> list[float]:
        del text
        return [1.0]


class ScriptUseCasePlanner:
    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        del messages, kwargs
        return LLMResponse(
            content=json.dumps(
                {
                    "use_cases": [
                        {
                            "name": "家庭影音",
                            "description": "用显示、声音和佩戴设备组成观影与听歌场景。",
                            "category_ids": [
                                "monitor-4k",
                                "speaker-conference",
                                "headphones-anc",
                            ],
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            model="test",
        )


def _provider_facts(
    payload: dict[str, Any], tags: tuple[str, str] = CATALOG_DATA_TAGS
) -> dict[str, Any]:
    """Tool payloads wrap provider facts in a delimited block; parse it out."""
    block = payload["catalog_data"] if tags == CATALOG_DATA_TAGS else payload["graph_data"]
    open_tag, close_tag = tags
    assert block.startswith(open_tag) and block.endswith(close_tag)
    return cast(dict[str, Any], json.loads(block[len(open_tag) : -len(close_tag)].strip()))


@pytest.fixture(autouse=True)
def blocked_sockets(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Catalog discovery tests forbid external sockets")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    yield


@pytest.fixture
async def shop(tmp_path) -> AsyncIterator[tuple[PurchaseService, async_sessionmaker[AsyncSession]]]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/discovery.sqlite")
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with maker() as db:
        db.add(User(id=1, email="discovery@unit.invalid", hashed_password="!"))
        await db.commit()
    port = MockCommercePort(maker)
    yield PurchaseService(maker, port), maker
    await engine.dispose()


async def test_third_distinct_zero_result_category_is_bounded(shop) -> None:
    service, _maker = shop
    provider_queries: list[str] = []
    original_search = service.port.search_products

    async def tracking_search(*args: Any, **kwargs: Any) -> Any:
        if args[1]:
            provider_queries.append(str(args[1]))
        return await original_search(*args, **kwargs)

    service.port.search_products = tracking_search
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    for query in ("保健食品", "母婴食品"):
        result = await registry.execute("commerce:search_products", {"query": query}, user_id=1)
        assert result.success
    assert provider_queries == ["保健食品", "母婴食品"]

    exhausted = await registry.execute(
        "commerce:search_products", {"query": "第三方保健食品"}, user_id=1
    )
    assert not exhausted.success
    assert "exhausted" in exhausted.message
    assert provider_queries == ["保健食品", "母婴食品"]


async def test_empty_filtered_searches_do_not_exhaust_category_discovery(shop) -> None:
    service, _maker = shop
    registry = create_commerce_tools(service, 1, [], None)
    for query in ("保健食品", "母婴食品"):
        result = await registry.execute(
            "commerce:search_products",
            {"query": query, "attributes": {"颜色": ["不存在的颜色"]}},
            user_id=1,
        )
        assert result.success
    result = await registry.execute(
        "commerce:search_products", {"query": "第三方保健食品"}, user_id=1
    )
    assert result.success


async def _count(maker: async_sessionmaker[AsyncSession], model: Any) -> int:
    async with maker() as db:
        value = await db.scalar(select(func.count()).select_from(model))
        assert value is not None
        return int(value)


# --- provider modes answer one typed method -------------------------------


async def test_mock_port_publishes_the_family_taxonomy(shop) -> None:
    service, _maker = shop
    taxonomy = await service.discover_catalog(1)
    assert isinstance(taxonomy, CatalogTaxonomy)
    family_ids = {str(item["product_id"]) for item in CATALOG}
    assert {category.category_id for category in taxonomy.categories} == family_ids
    for category in taxonomy.categories:
        assert category.description
        (attribute,) = category.attributes
        assert attribute.allowed_values
        # Typed facts only — no user-language alias list rides the taxonomy.
        assert set(category.model_dump()) == {
            "category_id",
            "name",
            "description",
            "attributes",
        }


async def test_mock_port_rejects_invalid_owner(shop) -> None:
    _service, maker = shop
    port = MockCommercePort(maker)
    with pytest.raises(ProviderRejected):
        await port.catalog_categories(0)


async def test_external_adapter_matches_the_documented_wire() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=TAXONOMY_JSON)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        port = ExternalCommercePort(BASE_URL, token=TOKEN, client=client)
        taxonomy = await port.catalog_categories(7)
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/commerce/categories"
    assert seen[0].url.params["owner_user_id"] == "7"
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert [category.name for category in taxonomy.categories] == ["人体工学鼠标", "机械键盘"]
    assert taxonomy.categories[0].attributes[0].allowed_values[:2] == ["右手型", "左手型"]


async def test_external_adapter_keeps_the_wire_typed() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"categories": []}))
    ) as client:
        port = ExternalCommercePort(BASE_URL, client=client)
        with pytest.raises(ProviderUnknown):
            await port.catalog_categories(7)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="ok"))
    ) as client:
        port = ExternalCommercePort(BASE_URL, client=client)
        with pytest.raises(ProviderUnknown):
            await port.catalog_categories(7)


def test_external_wire_contract_matches_the_provider_service(tmp_path) -> None:
    """The adapter's documented path is served verbatim by the provider app."""
    with TestClient(
        create_app(
            CommerceProviderSettings(
                database_path=str(tmp_path / "provider.sqlite3"), auth_token=""
            )
        )
    ) as client:
        response = client.get("/commerce/categories", params={"owner_user_id": 1})
        assert response.status_code == 200
        body = response.json()
        assert body["categories"]
        assert CatalogTaxonomy.model_validate(body).categories[0].name


# --- discovery is read-only ------------------------------------------------


async def test_discovery_never_creates_or_seeds_state(shop) -> None:
    service, maker = shop
    taxonomy = await service.discover_catalog(1)
    assert taxonomy.categories
    assert await _count(maker, PurchaseSession) == 0
    assert await _count(maker, MockCommerceReceipt) == 0
    assert await _count(maker, MockCommerceObject) == 0
    assert await service.active(1) is None


async def test_discover_tool_stages_no_purchase_view(shop) -> None:
    service, maker = shop
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    result = await registry.execute("commerce:discover_catalog", {}, user_id=1)
    assert isinstance(result, ToolResult)
    assert result.success
    # No-args discovery is the compact index: id + name per category, with a
    # bounded detail pull as the second level.
    facts = _provider_facts(result.data)
    index = facts["catalog_category_index"]
    assert index and index[0]["name"]
    assert len(index) == facts["category_count"]
    assert set(index[0]) == {"category_id", "name"}
    assert "catalog_categories" not in result.data
    assert result.data["source"] == "provider-data"
    assert result.data["detail_hint"]
    assert views == []
    assert await _count(maker, PurchaseSession) == 0


async def test_discover_tool_detail_pull_is_bounded_and_validated(shop) -> None:
    service, maker = shop
    taxonomy = await service.discover_catalog(1)
    chosen = [category.category_id for category in taxonomy.categories[:3]]

    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    result = await registry.execute(
        "commerce:discover_catalog", {"category_ids": chosen}, user_id=1
    )
    assert isinstance(result, ToolResult)
    assert result.success
    detail = _provider_facts(result.data)["catalog_categories"]["categories"]
    assert [category["category_id"] for category in detail] == chosen
    for category in detail:
        assert set(category) == {"category_id", "name", "description", "attributes"}
    assert views == []
    assert await _count(maker, PurchaseSession) == 0

    # Unknown ids are a definitive refusal, not an empty fact sheet.
    missing = await registry.execute(
        "commerce:discover_catalog", {"category_ids": ["does-not-exist"]}, user_id=1
    )
    assert isinstance(missing, ToolResult)
    assert not missing.success

    for invalid in ([], ["a"] * 17, ["x" * 65], [123]):
        bad = await registry.execute(
            "commerce:discover_catalog", {"category_ids": invalid}, user_id=1
        )
        assert isinstance(bad, ToolResult)
        assert not bad.success


async def test_discover_tool_is_exported_with_a_two_level_schema(shop) -> None:
    service, _maker = shop
    registry = create_commerce_tools(service, 1, [], None)
    exported = {
        schema["function"]["name"]: schema["function"] for schema in registry.to_function_schemas()
    }
    discover = exported["commerce_discover_catalog"]
    assert discover["parameters"] == {
        "type": "object",
        "properties": {
            "category_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": 64},
                "minItems": 1,
                "maxItems": 16,
                "description": (
                    "Category ids from the compact index; omit to list all categories. "
                    "Each id pull returns full attribute detail."
                ),
            },
        },
        "required": [],
        "additionalProperties": False,
    }
    assert "authoritative" in discover["description"] and "Read-only" in discover["description"]


async def test_product_graph_is_semantic_context_not_commerce_facts(shop) -> None:
    """The existing graph holds category semantics; provider facts stay external."""

    service, maker = shop
    taxonomy = await service.discover_catalog(1)
    graph = RecordingGraphClient()
    product_graph = CommerceGraphService(graph, StaticEmbeddings())

    projected = await product_graph.refresh_projection(taxonomy)
    assert projected == {
        "categories": len(taxonomy.categories),
        "attributes": sum(len(category.attributes) for category in taxonomy.categories),
        "use_cases": 0,
        "relations": sum(len(category.attributes) for category in taxonomy.categories),
    }
    category_entities = [entity for entity in graph.entities if entity.type == "CommerceCategory"]
    assert len(category_entities) == len(taxonomy.categories)
    assert all(entity.embedding for entity in category_entities)
    projection_json = json.dumps(
        [entity.properties for entity in graph.entities], ensure_ascii=False, default=str
    )
    assert "alias" not in projection_json.lower()
    assert "sku" not in projection_json.lower()
    assert "price" not in projection_json.lower()

    facts = await product_graph.search("家庭影音", top_k=1)
    assert facts and "音箱" in facts[0].name
    assert facts[0].attributes

    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None, commerce_graph=product_graph)
    exported = {
        schema["function"]["name"]: schema["function"] for schema in registry.to_function_schemas()
    }
    assert "commerce_graph_context" in exported
    result = await registry.execute(
        "commerce:graph_context", {"query": "家庭影音", "top_k": 1}, user_id=1
    )
    assert isinstance(result, ToolResult)
    assert result.success
    graph = _provider_facts(result.data, GRAPH_DATA_TAGS)["commerce_graph"]
    assert graph["semantic_only"] is True
    assert "音箱" in graph["facts"][0]["name"]
    assert views == []
    assert await _count(maker, PurchaseSession) == 0


async def test_llm_projects_product_use_case_communities(shop) -> None:
    """The LLM infers graph use-case edges; provider categories remain nodes."""

    service, _maker = shop
    taxonomy = await service.discover_catalog(1)
    graph = RecordingGraphClient()
    product_graph = CommerceGraphService(
        graph,
        StaticEmbeddings(),
        semantic_planner=ScriptUseCasePlanner(),
    )
    projected = await product_graph.refresh_projection(taxonomy)
    attribute_count = sum(len(category.attributes) for category in taxonomy.categories)
    assert projected == {
        "categories": len(taxonomy.categories),
        "attributes": attribute_count,
        "use_cases": 1,
        "relations": attribute_count + 3,
    }

    facts = await product_graph.search("家庭影音", top_k=1)
    assert {fact.name for fact in facts} == {
        "4K显示器",
        "会议音箱",
        "轻音降噪耳机",
    }
    assert all(fact.matched_use_cases for fact in facts)
    assert all(fact.attributes for fact in facts)


def test_graph_tool_is_absent_without_wired_graph(shop) -> None:
    service, _maker = shop
    registry = create_commerce_tools(service, 1, [], None)
    exported = {schema["function"]["name"] for schema in registry.to_function_schemas()}
    assert "commerce_graph_context" not in exported


# --- the LLM owns open-need mapping ----------------------------------------


async def test_open_need_discovers_then_maps_a_standard_category(shop) -> None:
    service, _maker = shop
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    planner = ScriptedPlanner(
        [
            ("discover_catalog", {}),
            # The model's own semantic pick from the taxonomy — no alias table.
            ("search_products", {"query": "人体工学鼠标"}),
        ]
    )
    agent = AgentService(planner, registry, max_steps=6, system_prompt=COMMERCE_PROMPT)
    result = await agent.run("天天码字手腕越来越疼，想换个舒服点的", user_id=1)
    assert result.executed_tools == ["commerce_discover_catalog", "commerce_search_products"]
    assert all("commerce_discover_catalog" in names for names in planner.seen_tools[:2])
    catalog = next(block for block in views[-1].blocks if isinstance(block, CatalogBlock))
    assert catalog.items
    assert all("人体工学鼠标" in item.name for item in catalog.items)


async def test_zero_result_need_recovers_through_discovery(shop) -> None:
    service, _maker = shop
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    planner = ScriptedPlanner(
        [
            # A novel open phrasing: lexical search finds nothing.
            ("search_products", {"query": "桌面上一堆线乱成一团"}),
            ("discover_catalog", {}),
            # The model remaps the need onto a standard category name.
            ("search_products", {"query": "桌面拓展坞"}),
        ]
    )
    agent = AgentService(planner, registry, max_steps=6, system_prompt=COMMERCE_PROMPT)
    result = await agent.run("桌面上一堆线乱成一团，有办法吗", user_id=1)
    assert result.executed_tools == [
        "commerce_search_products",
        "commerce_discover_catalog",
        "commerce_search_products",
    ]
    first, last = views[0], views[-1]
    assert next(b for b in first.blocks if isinstance(b, CatalogBlock)).items == []
    assert next(b for b in last.blocks if isinstance(b, CatalogBlock)).items


async def test_multi_category_need_keeps_every_searched_category(shop) -> None:
    """An open setup need keeps category diversity within five visible SKUs."""
    service, _maker = shop
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    planner = ScriptedPlanner(
        [
            ("discover_catalog", {}),
            ("search_products", {"query": "4K显示器", "page_size": 5}),
            ("search_products", {"query": "机械键盘", "page_size": 5}),
            ("search_products", {"query": "人体工学鼠标", "page_size": 5}),
        ]
    )
    agent = AgentService(planner, registry, max_steps=6, system_prompt=COMMERCE_PROMPT)
    await agent.run("帮我配一个远程办公角落", user_id=1)
    catalog = next(block for block in views[-1].blocks if isinstance(block, CatalogBlock))
    names = "\n".join(item.name for item in catalog.items)
    assert all(term in names for term in ("4K显示器", "机械键盘", "人体工学鼠标"))
    assert len(catalog.items) == 5
    assert len({item.sku_id for item in catalog.items}) == len(catalog.items)
    assert catalog.total_estimate > len(catalog.items)
    projection = describe(views[-1])
    numbered_products = [
        line
        for line in projection.splitlines()
        if len(line) > 3 and line[0].isdigit() and line[1:3] == ". "
    ]
    assert len(numbered_products) == 5
    assert "本轮最多展示5个候选" in projection


async def test_same_query_pagination_keeps_provider_order(shop) -> None:
    """Paging one category must not interleave page one with page two."""

    service, _maker = shop
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    first_call = await registry.execute(
        "commerce:search_products", {"query": "音箱", "page_size": 3}, user_id=1
    )
    assert isinstance(first_call, ToolResult)
    assert first_call.success
    first = next(block for block in views[-1].blocks if isinstance(block, CatalogBlock))
    assert first.next_page_token is not None
    pair = [row.sku_id for row in first.items[:2]]
    compared = await registry.execute(
        "commerce:compare_products", {"sku_ids": pair, "attribute_keys": ["库存"]}, user_id=1
    )
    assert compared.success

    second_call = await registry.execute(
        "commerce:search_products",
        {"query": "音箱", "page_size": 3, "page_token": first.next_page_token},
        user_id=1,
    )
    assert isinstance(second_call, ToolResult)
    assert second_call.success
    merged = next(block for block in views[-1].blocks if isinstance(block, CatalogBlock))
    assert 3 < len(merged.items) <= 5
    assert [item.sku_id for item in merged.items[: len(first.items)]] == [
        item.sku_id for item in first.items
    ]
    assert merged.next_page_token is None
    assert [row.sku_id for row in views[-1].comparison.items] == pair
    replacement = await registry.execute("commerce:search_products", {"query": "耳机"}, user_id=1)
    assert replacement.success
    assert views[-1].comparison is None


async def test_model_overview_uses_bounded_provider_window_and_preserves_raw_paging(shop):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()
    calls = []

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        calls.append((page_size, page_token, filters))
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    service.port.search_products = search
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    result = await registry.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "attributes": {"降噪": ["主动降噪"]},
            "max_price": 400,
            "group_by_model": True,
        },
        user_id=1,
    )
    assert result.success
    overview = next(b for b in views[-1].blocks if isinstance(b, CatalogBlock))
    assert calls[0][0] == 20
    assert len(overview.items) == 5
    assert len({item.product_id for item in overview.items}) == 5
    assert {item.attributes["类型"] for item in overview.items} == {"入耳式", "头戴式"}
    assert all(
        item.attributes["降噪"] == "主动降噪" and item.unit_price_minor <= 40000
        for item in overview.items
    )
    assert overview.next_page_token is None
    raw_views: list[CommerceView] = []
    raw = create_commerce_tools(service, 1, raw_views, None)
    result = await raw.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "attributes": {"降噪": ["主动降噪"], "颜色": ["白色"]},
            "page_size": 5,
        },
        user_id=1,
    )
    assert result.success
    page = next(b for b in raw_views[-1].blocks if isinstance(b, CatalogBlock))
    assert calls[-1][0] == 5
    assert all(item.attributes["颜色"] == "白色" for item in page.items)
    assert page.next_page_token is not None


async def test_explicit_required_attributes_rank_without_excluding_candidates(shop):
    from app.commerce_provider.catalog import VirtualCatalog, default_taxonomy

    service, _maker = shop
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    service.port.search_products = search

    async def taxonomy(_owner):
        return default_taxonomy()

    service.discover_catalog = taxonomy
    views: list[CommerceView] = []

    async def context():
        return {
            "fields": {
                "goal": {"source": "explicit", "evidence": "推荐耳机"},
                "must_have": {"source": "explicit", "evidence": "主动降噪"},
            }
        }

    registry = create_commerce_tools(
        service,
        1,
        views,
        None,
        user_message="推荐耳机，必须主动降噪",
        shopping_context_reader=context,
    )
    result = await registry.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "page_size": 5,
            "group_by_model": False,
            "required_attributes": {"evidence": "主动降噪", "attributes": {"降噪": ["主动降噪"]}},
        },
        user_id=1,
    )
    assert result.success
    items = next(b for b in views[-1].blocks if isinstance(b, CatalogBlock)).items
    original = catalog.search(query="耳机", page_size=5).items
    assert {item.sku_id for item in items} == {item.sku_id for item in original}
    assert [item.attributes["降噪"] for item in items] == sorted(
        [item.attributes["降噪"] for item in original], key=lambda value: value != "主动降噪"
    )


async def test_catalog_literal_fallback_after_search_before_context_update(shop):
    from app.commerce_provider.catalog import VirtualCatalog, default_taxonomy

    service, _maker = shop
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    service.port.search_products = search

    async def taxonomy(_owner):
        return default_taxonomy()

    service.discover_catalog = taxonomy
    views: list[CommerceView] = []
    refresh: list[Callable[[dict[str, Any]], list[CatalogItem]]] = []
    registry = create_commerce_tools(
        service, 1, views, None, user_message="推荐耳机，必须主动降噪", requirement_refresh=refresh
    )
    result = await registry.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "page_size": 5,
            "group_by_model": False,
        },
        user_id=1,
    )
    assert result.success
    assert isinstance(views[-1].blocks[0], CatalogBlock)
    assert all(not item.requirement_conditions for item in views[-1].blocks[0].items)
    updated = refresh[0](
        {
            "fields": {
                "goal": {"source": "explicit", "evidence": "推荐耳机"},
                "must_have": {"source": "explicit", "evidence": "必须主动降噪"},
            }
        }
    )
    assert any(item.requirement_conditions for item in updated)
    assert all(item.requirement_conditions for item in updated)


@pytest.mark.parametrize("use_mapping", [False, True])
@pytest.mark.parametrize(
    "query,axis,required,sort",
    [
        ("显示器", "分辨率", "4K", "price_asc"),
        ("机械键盘", "颜色", "白色", "relevance"),
        ("机械键盘", "连接", "2.4G无线", "price_desc"),
        ("上衣T恤", "尺码", "L", "newest"),
    ],
)
async def test_required_attributes_checked_across_sort_and_page(
    shop, query, axis, required, sort, use_mapping
):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _ = shop
    catalog = VirtualCatalog()

    async def search(_owner, query, **options):
        return catalog.search(query=query, **options)

    async def taxonomy(_owner):
        # The shopping agent sees only what survives the actual provider wire.
        return CatalogTaxonomy.model_validate_json(catalog.taxonomy().model_dump_json())

    service.port.search_products = search
    service.discover_catalog = taxonomy
    evidence = f"必须{required}"
    fields = {
        "goal": {"source": "explicit", "evidence": query},
        "must_have": {"source": "explicit", "evidence": evidence},
    }

    async def context():
        return {"fields": fields}

    args = {"query": query, "sort": sort, "page_size": 5}
    if use_mapping:
        args["required_attributes"] = {"evidence": evidence, "attributes": {axis: [required]}}
    current = None
    token = None
    for message in (f"{query}，{evidence}。", "下一页"):
        views: list[CommerceView] = []
        registry = create_commerce_tools(
            service, 1, views, current, user_message=message, shopping_context_reader=context
        )
        result = await registry.execute("commerce:search_products", args, user_id=1)
        assert result.success
        current = views[-1]
        page = next(block for block in current.blocks if isinstance(block, CatalogBlock))
        expected = catalog.search(query=query, page_size=5, sort=sort, page_token=token)
        assert page.items and page.next_page_token == expected.next_page_token
        if sort != "relevance" or token:
            assert [item.sku_id for item in page.items] == [item.sku_id for item in expected.items]
        for item in page.items:
            assert item.requirement_conditions[0].attribute == axis
            assert bool(item.requirement_conflicts) == (item.attributes[axis] != required)
        assert any(item.requirement_conflicts for item in page.items)
        token = page.next_page_token
        assert token
        args = {"query": query, "sort": sort, "page_size": 5, "page_token": token}

    # Changing a need invalidates earlier checks rather than silently
    # interpreting the old page as proof of a new constraint.
    fields.pop("must_have")
    views = []
    registry = create_commerce_tools(
        service, 1, views, current, user_message="下一页", shopping_context_reader=context
    )
    result = await registry.execute("commerce:search_products", args, user_id=1)
    assert result.success
    page = next(block for block in views[-1].blocks if isinstance(block, CatalogBlock))
    assert all(
        not item.requirement_conditions and not item.requirement_conflicts for item in page.items
    )


async def test_restored_single_sku_reaffirmed_requirement_without_tools(shop):
    from datetime import UTC, datetime

    from app.commerce_provider.catalog import default_taxonomy

    service, _maker = shop

    async def taxonomy(_owner):
        return default_taxonomy()

    service.discover_catalog = taxonomy
    reviews: list[RequirementReview] = []
    text = "请查看 SKU-00007168 这款耳机的规格，我的必要条件是主动降噪。"
    create_commerce_tools(service, 1, [], None, user_message=text, requirement_review=reviews)
    item = CatalogItem(
        product_id="p",
        sku_id="SKU-00007168",
        category_id="headphone",
        name="耳机",
        description="",
        attributes={"降噪": "无降噪"},
        unit_price_minor=100,
        available_quantity=1,
        max_order_quantity=1,
    )
    view = CommerceView(
        purchase_id="p",
        version=0,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item], total_estimate=1)],
    )
    context = {
        "fields": {
            "must_have": {"source": "explicit", "value": "主动降噪", "evidence": "之前要求主动降噪"}
        }
    }
    checked = await reviews[0](view, context)
    assert isinstance(checked.blocks[0], CatalogBlock)
    assert checked.blocks[0].items[0].requirement_conflicts[0].actual == "无降噪"
    assert checked.blocks[0].items[0].requirement_conditions[0].evidence == "主动降噪"


async def test_scope_and_authoritative_axis_limit_candidate_checks(shop):
    from datetime import UTC, datetime

    from app.commerce_provider.catalog import default_taxonomy

    service, _maker = shop

    async def taxonomy(_owner):
        return default_taxonomy()

    service.discover_catalog = taxonomy

    def item(sku: str, category: str) -> CatalogItem:
        return CatalogItem(
            product_id=sku,
            sku_id=sku,
            category_id=category,
            name=sku,
            description="",
            attributes={"连接": "蓝牙", "颜色": "黑色"},
            unit_price_minor=100,
            available_quantity=1,
            max_order_quantity=1,
        )

    def view(items: list[CatalogItem]) -> CommerceView:
        return CommerceView(
            purchase_id="p",
            version=0,
            stage="shopping",
            snapshot_at=datetime.now(UTC),
            blocks=[CatalogBlock(items=items, total_estimate=len(items))],
        )

    async def review(
        text: str, goal: str, requirement: str, items: list[CatalogItem]
    ) -> list[CatalogItem]:
        callbacks: list[RequirementReview] = []
        create_commerce_tools(service, 1, [], None, user_message=text, requirement_review=callbacks)
        context = {
            "fields": {
                "goal": {"source": "explicit", "evidence": goal},
                "must_have": {"source": "explicit", "evidence": requirement},
            }
        }
        block = (await callbacks[0](view(items), context)).blocks[0]
        assert isinstance(block, CatalogBlock)
        return block.items

    headsets = [item("a", "headphone"), item("b", "headphone")]
    results = await review("推荐耳机，必要条件是有线", "推荐耳机", "有线", headsets)
    assert all(row.requirement_conflicts[0].actual == "蓝牙" for row in results)
    mixed = [item("a", "headphone"), item("b", "keyboard")]
    results = await review(
        "推荐耳机和机械键盘，必要条件是有线", "推荐耳机和机械键盘", "有线", mixed
    )
    assert all(not row.requirement_conditions and not row.requirement_conflicts for row in results)
    # A changed or withdrawn condition must not be inferred from an older one.
    results = await review("推荐耳机，取消有线要求", "推荐耳机", "有线", headsets)
    assert all(not row.requirement_conditions and not row.requirement_conflicts for row in results)


async def test_restored_sku_does_not_claim_another_products_requirement(shop):
    from datetime import UTC, datetime

    from app.commerce_provider.catalog import default_taxonomy
    from app.models.schemas.commerce import RequirementCondition, RequirementConflict

    service, _maker = shop

    async def taxonomy(_owner):
        return default_taxonomy()

    service.discover_catalog = taxonomy
    old = RequirementCondition(
        attribute="降噪", expected="主动降噪", evidence="主动降噪", allowed_values=["主动降噪"]
    )
    conflict = RequirementConflict(**old.model_dump(), actual="无降噪")
    item = CatalogItem(
        product_id="p",
        sku_id="SKU-00007168",
        category_id="headphone",
        name="耳机",
        description="",
        attributes={"降噪": "无降噪"},
        unit_price_minor=100,
        available_quantity=1,
        max_order_quantity=1,
        requirement_conditions=[old],
        requirement_conflicts=[conflict],
    )
    view = CommerceView(
        purchase_id="p",
        version=0,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item], total_estimate=1)],
    )
    text = "SKU-00007168这款耳机，另一件必须主动降噪"
    callbacks: list[RequirementReview] = []
    create_commerce_tools(service, 1, [], None, user_message=text, requirement_review=callbacks)
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "主动降噪"}}}
    checked = await callbacks[0](view, context)
    assert isinstance(checked.blocks[0], CatalogBlock)
    # The necessary clause identifies a different object; it cannot establish
    # a condition for this SKU, including a carried historical warning.
    assert not checked.blocks[0].items[0].requirement_conditions
    assert not checked.blocks[0].items[0].requirement_conflicts
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "必须主动降噪"}}}
    checked = await callbacks[0](view, context)
    assert isinstance(checked.blocks[0], CatalogBlock)
    assert not checked.blocks[0].items[0].requirement_conditions
    assert not checked.blocks[0].items[0].requirement_conflicts


async def test_broad_recommendation_defaults_to_distinct_models_but_variant_search_keeps_cursor(
    shop,
):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()
    calls = []

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        calls.append((page_size, page_token))
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    service.port.search_products = search
    views: list[CommerceView] = []
    registry = create_commerce_tools(
        service, 1, views, None, user_message="推荐400元内的主动降噪耳机"
    )
    result = await registry.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "attributes": {"降噪": ["主动降噪"]},
            "max_price": 400,
        },
        user_id=1,
    )
    assert result.success
    overview = next(b for b in views[-1].blocks if isinstance(b, CatalogBlock))
    assert calls[-1] == (20, None)
    assert len(overview.items) == 5
    assert len({item.product_id for item in overview.items}) == 5
    assert overview.next_page_token is None
    assert all(item.attributes["降噪"] == "主动降噪" for item in overview.items)

    variants: list[CommerceView] = []
    variant_registry = create_commerce_tools(
        service, 1, variants, None, user_message="推荐白色耳机"
    )
    result = await variant_registry.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "attributes": {"颜色": ["白色"]},
        },
        user_id=1,
    )
    assert result.success
    page = next(b for b in variants[-1].blocks if isinstance(b, CatalogBlock))
    assert calls[-1] == (5, None)
    assert page.next_page_token is not None
    assert all(item.attributes["颜色"] == "白色" for item in page.items)


def test_automatic_model_overview_respects_specific_or_paginated_requests():
    from app.services.commerce.tools import _automatic_model_overview

    assert _automatic_model_overview({"query": "耳机"}, "推荐两款耳机")
    assert _automatic_model_overview({"query": "400元以内耳机"}, "预算400元，推荐两款不同型号")
    assert _automatic_model_overview(
        {"query": "headphones"}, "recommend two different models under 400"
    )
    assert _automatic_model_overview({"query": "耳机"}, "送女友一副降噪耳机，预算400元内")
    assert _automatic_model_overview({"query": "显示器"}, "想买个显示器，24英寸")
    for message in (
        "推荐白色耳机",
        "推荐这款的其他颜色",
        "推荐 SKU-123",
        "推荐后换一批",
        "recommend more headphones",
    ):
        assert not _automatic_model_overview({"query": "耳机"}, message)
    assert not _automatic_model_overview({"query": "耳机", "page_token": "5"}, "推荐耳机")
    assert not _automatic_model_overview({"query": "耳机", "sort": "price_asc"}, "推荐耳机")
    assert not _automatic_model_overview(
        {"query": "耳机", "attributes": {"颜色": ["黑色"]}}, "推荐耳机"
    )
    assert not _automatic_model_overview({"query": "Astro A0008"}, "推荐耳机")
    for message in ("推荐索尼WH1000XM5耳机", "想买B2B3耳机", "推荐型号M5耳机", "推荐123abc耳机"):
        assert not _automatic_model_overview({"query": "耳机"}, message)
    for query in ("索尼WH1000XM5耳机", "B2B3", "型号M5", "123abc"):
        assert not _automatic_model_overview({"query": query}, "推荐耳机")
    assert _automatic_model_overview({"query": "24英寸显示器"}, "想买24英寸显示器，预算400元")


def test_model_representatives_prefer_equivalent_in_stock_variant():
    from app.services.commerce.tools import _model_representatives

    item = CatalogItem(
        product_id="p1",
        sku_id="black",
        name="Headphones",
        description="",
        attributes={"颜色": "黑色", "类型": "头戴式"},
        unit_price_minor=100,
        available_quantity=0,
        max_order_quantity=1,
    )
    different = item.model_copy(
        update={
            "sku_id": "different",
            "available_quantity": 3,
            "attributes": {"颜色": "灰色", "类型": "入耳式"},
        }
    )
    white = item.model_copy(
        update={
            "sku_id": "white",
            "available_quantity": 2,
            "attributes": {"颜色": "白色", "类型": "头戴式"},
        }
    )
    assert _model_representatives([item, different], 1)[0].sku_id == "black"
    assert _model_representatives([item, different, white], 1)[0].sku_id == "white"


async def test_candidate_search_survives_unavailable_optional_ranking_context(shop):
    service, _maker = shop
    views: list[CommerceView] = []

    async def context():
        raise RuntimeError("context unavailable")

    registry = create_commerce_tools(
        service,
        1,
        views,
        None,
        user_message="请推荐主动降噪耳机",
        shopping_context_reader=context,
    )
    result = await registry.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "required_attributes": {"evidence": "主动降噪", "attributes": {"降噪": ["主动降噪"]}},
        },
        user_id=1,
    )
    assert result.success
    assert any(isinstance(block, CatalogBlock) and block.items for block in views[-1].blocks)


def test_required_ranking_preserves_unknowns_and_requires_current_evidence():
    from app.services.commerce.tools import _rank_required_attributes

    def product(sku: str, attrs: dict[str, str]) -> CatalogItem:
        return CatalogItem(
            product_id=sku,
            sku_id=sku,
            name=sku,
            description="",
            attributes=attrs,
            unit_price_minor=100,
            available_quantity=1,
            max_order_quantity=1,
        )

    items = [
        product("mismatch", {"size": "L"}),
        product("unknown", {}),
        product("match", {"size": "M"}),
    ]
    requirement = {"evidence": "中号", "attributes": {"size": ["M"]}}
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "中号"}}}
    # The source says 中号 but the proposed value M is not literal evidence.
    assert _rank_required_attributes(items, requirement, "我要中号", context) == items
    assert _rank_required_attributes(items, requirement, "我要大号", context) == items
    assert _rank_required_attributes(items, requirement, None, context) == items
    assert (
        _rank_required_attributes(
            items,
            requirement,
            "我要中号",
            {"fields": {"preferences": {"source": "explicit", "evidence": "中号"}}},
        )
        == items
    )
    assert (
        _rank_required_attributes(
            items,
            requirement,
            "我要中号",
            {"fields": {"must_have": {"source": "inferred", "evidence": "中号"}}},
        )
        == items
    )


def test_explicit_requirement_conflicts_are_advisory_and_evidence_bound():
    from app.services.commerce.tools import _rank_required_attributes

    def product(sku: str, attrs: dict[str, str]) -> CatalogItem:
        return CatalogItem(
            product_id=sku,
            sku_id=sku,
            name=sku,
            description="",
            attributes=attrs,
            unit_price_minor=100,
            available_quantity=1,
            max_order_quantity=1,
        )

    items = [
        product("bad", {"降噪": "无降噪"}),
        product("unknown", {}),
        product("good", {"降噪": "主动降噪"}),
    ]
    evidence = "主动降噪"
    message = f"推荐耳机，必须{evidence}"
    requirement = {"evidence": evidence, "attributes": {"降噪": ["主动降噪"]}}
    context = {"fields": {"must_have": {"source": "explicit", "evidence": evidence}}}
    ranked = _rank_required_attributes(items, requirement, message, context)
    assert [item.sku_id for item in ranked] == ["good", "unknown", "bad"]
    assert ranked[0].requirement_conflicts == [] and ranked[1].requirement_conflicts == []
    assert ranked[2].model_dump()["requirement_conflicts"] == [
        {
            "attribute": "降噪",
            "expected": "主动降噪",
            "actual": "无降噪",
            "evidence": evidence,
            "allowed_values": ["主动降噪"],
        }
    ]
    for text in (
        "不要主动降噪蓝牙耳机",
        "无主动降噪耳机",
        "没有主动降噪耳机",
        "非主动降噪耳机",
        "主动降噪或者蓝牙耳机",
    ):
        req = {"evidence": text, "attributes": {"降噪": ["主动降噪"]}}
        ctx = {"fields": {"must_have": {"source": "explicit", "evidence": text}}}
        assert all(
            not item.requirement_conflicts
            for item in _rank_required_attributes(items, req, text, ctx)
        )
    assert _rank_required_attributes(items, requirement, "改成普通耳机", context) == items


def test_catalog_literal_fallback_requires_unambiguous_explicit_evidence():
    from app.services.commerce.tools import _catalog_requirement_mapping, _rank_required_attributes

    def item(sku: str, attributes: dict[str, str]) -> CatalogItem:
        return CatalogItem(
            product_id=sku,
            sku_id=sku,
            name=sku,
            description="",
            attributes=attributes,
            unit_price_minor=100,
            available_quantity=1,
            max_order_quantity=1,
        )

    items = [
        item("yes", {"降噪": "主动降噪"}),
        item("no", {"降噪": "被动降噪"}),
        item("unknown", {}),
    ]
    text = "必须主动降噪"
    ctx = {"fields": {"must_have": {"source": "explicit", "evidence": text}}}
    mapping = _catalog_requirement_mapping(items, text, ctx)
    assert mapping == {"evidence": text, "attributes": {"降噪": ["主动降噪"]}}
    checked = _rank_required_attributes(items, mapping, text, ctx)
    assert checked[-1].sku_id == "no" and checked[-1].requirement_conflicts[0].actual == "被动降噪"
    assert not next(item for item in checked if item.sku_id == "unknown").requirement_conflicts
    for phrase in ("不要主动降噪", "主动降噪或被动降噪"):
        assert (
            _catalog_requirement_mapping(
                items, phrase, {"fields": {"must_have": {"source": "explicit", "evidence": phrase}}}
            )
            is None
        )
    assert (
        _catalog_requirement_mapping(
            items, text, {"fields": {"must_have": {"source": "inferred", "evidence": text}}}
        )
        is None
    )
    assert (
        _catalog_requirement_mapping(items + [item("ambiguous", {"模式": "主动降噪"})], text, ctx)
        is None
    )
    mixed = "必须主动降噪，最好黑色"
    assert (
        _catalog_requirement_mapping(
            items, mixed, {"fields": {"must_have": {"source": "explicit", "evidence": mixed}}}
        )
        is None
    )
    wrong = {"evidence": text, "attributes": {"连接": ["主动降噪"]}}
    assert all(
        not item.requirement_conflicts
        for item in _rank_required_attributes(
            items + [item("connection", {"连接": "蓝牙"})], wrong, text, ctx
        )
    )


def test_catalog_vocabulary_identifies_single_sku_conflict_without_category_guessing():
    from app.commerce_provider.catalog import default_taxonomy
    from app.services.commerce.tools import _catalog_requirement_mapping, _rank_required_attributes

    item = CatalogItem(
        product_id="p",
        sku_id="s",
        name="耳机",
        description="",
        attributes={"降噪": "无降噪"},
        unit_price_minor=100,
        available_quantity=1,
        max_order_quantity=1,
    )
    text = "必须主动降噪"
    ctx = {"fields": {"must_have": {"source": "explicit", "evidence": text}}}
    mapping = _catalog_requirement_mapping([item], text, ctx, default_taxonomy())
    assert mapping == {"evidence": text, "attributes": {"降噪": ["主动降噪"]}}
    assert (
        _rank_required_attributes([item], mapping, text, ctx)[0].requirement_conflicts[0].actual
        == "无降噪"
    )
    assert _catalog_requirement_mapping([item], text, ctx) is None


@pytest.mark.parametrize(
    "text",
    [
        "必须主动降噪耳机再加有线键盘",
        "必须主动降噪耳机有线也可以",
        "一台24英寸显示器加无线键盘",
        "需要主动降噪耳机但不要黑色",
        "must have active noise cancelling headphones plus a wired keyboard",
        "must have a 24 inch monitor and a wireless keyboard",
        "must have headphones with active noise cancelling but wired is optional",
    ],
)
def test_ambiguous_requirement_scope_never_applies_to_one_sku(text):
    from app.commerce_provider.catalog import default_taxonomy
    from app.services.commerce.tools import _catalog_requirement_mapping, _rank_required_attributes

    item = CatalogItem(
        product_id="p",
        sku_id="s",
        name="耳机",
        description="",
        attributes={"降噪": "主动降噪", "连接": "蓝牙"},
        unit_price_minor=100,
        available_quantity=1,
        max_order_quantity=1,
    )
    ctx = {"fields": {"must_have": {"source": "explicit", "evidence": text}}}
    assert _catalog_requirement_mapping([item], text, ctx, default_taxonomy()) is None
    # Even if the model proposes an attribute mapping, a wider multi-item
    # evidence span does not establish which item the condition belongs to.
    mapping = {"evidence": "有线", "attributes": {"连接": ["有线"]}}
    assert not _rank_required_attributes([item], mapping, text, ctx)[0].requirement_conflicts


def test_parallel_target_requires_distinct_unambiguous_provider_category():
    from app.commerce_provider.catalog import default_taxonomy
    from app.services.commerce.tools import _rank_required_attributes

    item = CatalogItem(
        product_id="p",
        sku_id="s",
        category_id="headphone",
        name="耳机",
        description="",
        attributes={"降噪": "无降噪"},
        unit_price_minor=100,
        available_quantity=1,
        max_order_quantity=1,
    )
    evidence = "主动降噪耳机"
    context = {"fields": {"must_have": {"source": "explicit", "evidence": evidence}}}
    mapping = {"evidence": evidence, "attributes": {"降噪": ["主动降噪"]}}
    names = [category.name for category in default_taxonomy().categories]
    for message in ("我要主动降噪耳机和一副耳机", "我要主动降噪耳机和一副无降噪耳机"):
        assert not _rank_required_attributes([item], mapping, message, context, "耳机", names)[
            0
        ].requirement_conflicts
    assert _rank_required_attributes(
        [item], mapping, "我要主动降噪耳机和一把键盘", context, "耳机", names
    )[0].requirement_conflicts


def test_all_available_candidates_can_conflict_with_a_verbatim_requirement():
    from app.services.commerce.tools import _rank_required_attributes

    def item(sku: str, attributes: dict[str, str]) -> CatalogItem:
        return CatalogItem(
            product_id=sku,
            sku_id=sku,
            name=sku,
            description="",
            attributes=attributes,
            unit_price_minor=100,
            available_quantity=1,
            max_order_quantity=1,
        )

    items = [item("27", {"尺寸": "27英寸"}), item("unknown", {}), item("32", {"尺寸": "32英寸"})]
    evidence = "必须是24英寸"
    requirement = {"evidence": evidence, "attributes": {"尺寸": ["24英寸"], "接口": ["HDMI"]}}
    context = {"fields": {"must_have": {"source": "explicit", "evidence": evidence}}}
    ranked = _rank_required_attributes(items, requirement, evidence, context)
    assert [product.sku_id for product in ranked] == ["27", "unknown", "32"]
    assert [product.requirement_conflicts[0].actual for product in (ranked[0], ranked[2])] == [
        "27英寸",
        "32英寸",
    ]
    assert ranked[1].requirement_conflicts == []
    assert all(
        condition.attribute == "尺寸"
        for product in ranked
        for condition in product.requirement_conditions
    )
    assert _rank_required_attributes(items, requirement, evidence, {"fields": {}}) == items
    assert _rank_required_attributes(items, requirement, "要27英寸", context) == items
    for alternative in ("不要24英寸", "24英寸或27英寸"):
        req = {"evidence": alternative, "attributes": {"尺寸": ["24英寸"]}}
        ctx = {"fields": {"must_have": {"source": "explicit", "evidence": alternative}}}
        assert all(
            not product.requirement_conflicts
            for product in _rank_required_attributes(items, req, alternative, ctx)
        )


def test_conflict_refresh_follows_live_facts_and_changed_requirements():
    from app.models.schemas.commerce import RequirementCondition, RequirementConflict
    from app.services.commerce.single_item_action import carry_requirement_conflicts

    item = CatalogItem(
        product_id="p",
        sku_id="s",
        name="item",
        description="",
        attributes={"降噪": "无降噪"},
        unit_price_minor=100,
        available_quantity=1,
        max_order_quantity=1,
        requirement_conflicts=[
            RequirementConflict(
                attribute="降噪",
                expected="主动降噪",
                actual="无降噪",
                evidence="主动降噪",
                allowed_values=["主动降噪"],
                scope_sku_id="s",
                scope_goal_evidence="",
            )
        ],
    )
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "主动降噪"}}}
    changed = item.model_copy(
        update={"attributes": {"降噪": "被动降噪"}, "requirement_conflicts": []}
    )
    assert (
        carry_requirement_conflicts(item, changed, context).requirement_conflicts[0].actual
        == "被动降噪"
    )
    for attrs in ({"降噪": "主动降噪"}, {}):
        assert not carry_requirement_conflicts(
            item, item.model_copy(update={"attributes": attrs}), context
        ).requirement_conflicts
    relaxed = {"fields": {"must_have": {"source": "explicit", "evidence": "不需要主动降噪"}}}
    assert not carry_requirement_conflicts(item, changed, relaxed).requirement_conflicts
    condition = RequirementCondition(
        attribute="降噪",
        expected="主动降噪",
        evidence="主动降噪",
        allowed_values=["主动降噪"],
        scope_sku_id="s",
        scope_goal_evidence="",
    )
    previously_matching = item.model_copy(
        update={
            "attributes": {"降噪": "主动降噪"},
            "requirement_conflicts": [],
            "requirement_conditions": [condition],
        }
    )
    assert (
        carry_requirement_conflicts(previously_matching, changed, context)
        .requirement_conflicts[0]
        .actual
        == "被动降噪"
    )
    matched_again = changed.model_copy(update={"attributes": {"降噪": "主动降噪"}})
    assert not carry_requirement_conflicts(item, matched_again, context).requirement_conflicts


def test_requirement_ranking_compares_case_insensitively():
    from app.services.commerce.tools import _rank_required_attributes

    def item(sku: str, value: str) -> CatalogItem:
        return CatalogItem(
            product_id=sku,
            sku_id=sku,
            name=sku,
            description="",
            attributes={"connection": value},
            unit_price_minor=100,
            available_quantity=1,
            max_order_quantity=1,
        )

    context = {"fields": {"must_have": {"source": "explicit", "evidence": "bluetooth"}}}
    items = [item("wired", "wired"), item("wireless", " Bluetooth ")]
    ranked = _rank_required_attributes(
        items,
        {"evidence": "bluetooth", "attributes": {"connection": ["bluetooth"]}},
        "bluetooth",
        context,
    )
    assert [item.sku_id for item in ranked] == ["wireless", "wired"]
    assert not ranked[0].requirement_conflicts and ranked[1].requirement_conflicts


def test_scoped_condition_follows_verified_target_and_goal_changes():
    from app.models.schemas.commerce import RequirementCondition
    from app.services.commerce.single_item_action import carry_requirement_conflicts

    condition = RequirementCondition(
        attribute="颜色",
        expected="黑色",
        evidence="黑色",
        allowed_values=["黑色"],
        scope_sku_id="s",
        scope_category_id="headphone",
        scope_category_name="耳机",
        scope_goal_evidence="推荐耳机",
    )
    item = CatalogItem(
        product_id="p",
        sku_id="s",
        category_id="headphone",
        name="耳机",
        description="",
        attributes={"颜色": "白色"},
        unit_price_minor=100,
        available_quantity=1,
        max_order_quantity=1,
        requirement_conditions=[condition],
    )

    def ctx(goal: str) -> dict[str, Any]:
        return {
            "fields": {
                "goal": {"source": "explicit", "evidence": goal},
                "must_have": {"source": "explicit", "evidence": "黑色"},
            }
        }

    assert carry_requirement_conflicts(item, item, ctx("推荐耳机")).requirement_conflicts
    assert carry_requirement_conflicts(item, item, ctx("购买耳机")).requirement_conflicts
    assert not carry_requirement_conflicts(item, item, ctx("推荐机械键盘")).requirement_conflicts
    assert not carry_requirement_conflicts(
        item, item.model_copy(update={"category_id": "keyboard"}), ctx("推荐耳机")
    ).requirement_conflicts
    legacy = item.model_copy(
        update={"requirement_conditions": [condition.model_copy(update={"scope_sku_id": None})]}
    )
    assert not carry_requirement_conflicts(legacy, legacy, ctx("推荐耳机")).requirement_conflicts


async def test_grouped_overview_rejects_raw_pagination_token(shop):
    service, _maker = shop
    registry = create_commerce_tools(service, 1, [], None)
    result = await registry.execute(
        "commerce:search_products",
        {
            "query": "耳机",
            "group_by_model": True,
            "page_token": "5",
        },
        user_id=1,
    )
    assert not result.success


async def test_grouped_multiple_searches_keep_bounded_distinct_representatives(shop):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    service.port.search_products = search
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    for query in ("耳机", "机械键盘"):
        result = await registry.execute(
            "commerce:search_products",
            {"query": query, "group_by_model": True},
            user_id=1,
        )
        assert result.success
    shown = next(block for block in views[-1].blocks if isinstance(block, CatalogBlock))
    assert len(shown.items) == 5
    assert len({item.product_id for item in shown.items}) == 5
    assert any("耳机" in item.name for item in shown.items)
    assert any("键盘" in item.name for item in shown.items)


async def test_unfiltered_out_of_stock_search_returns_in_stock_alternative(shop, monkeypatch):
    from app.models.schemas.commerce import CatalogPage

    service, _maker = shop
    base = CatalogItem(
        product_id="p1",
        sku_id="s1",
        name="Unavailable",
        description="",
        attributes={},
        unit_price_minor=100,
        available_quantity=0,
        max_order_quantity=1,
    )
    alternative = base.model_copy(update={"sku_id": "s2", "available_quantity": 5})

    async def search(_owner, _query, *, filters=None, **_kwargs):
        item = alternative if filters and filters.in_stock else base
        return CatalogPage(items=[item], total_estimate=1)

    monkeypatch.setattr(service.port, "search_products", search)
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    result = await registry.execute(
        "commerce:search_products", {"query": "example", "page_size": 1}, user_id=1
    )
    assert result.success
    blocks = [b for b in views[-1].blocks if isinstance(b, CatalogBlock)]
    assert [block.items[0].sku_id for block in blocks] == ["s1", "s2"]


async def test_same_query_updated_color_filter_replaces_prior_candidates(shop, monkeypatch):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()

    async def search(
        _owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None
    ):
        return catalog.search(
            query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token
        )

    monkeypatch.setattr(service.port, "search_products", search)
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    for color in ("黑色", "白色"):
        result = await registry.execute(
            "commerce:search_products",
            {
                "query": "耳机",
                "attributes": {"颜色": [color]},
                "group_by_model": True,
            },
            user_id=1,
        )
        assert result.success
        shown = next(b for b in views[-1].blocks if isinstance(b, CatalogBlock))
        assert shown.items and all(item.attributes["颜色"] == color for item in shown.items)


def test_semantic_layer_has_no_lexical_alias_table() -> None:
    """The taxonomy schema is facts-only; no alias field can carry routing."""
    schema = CatalogTaxonomy.model_json_schema()
    category_fields = set(schema["$defs"]["CatalogCategory"]["properties"])
    assert category_fields == {"category_id", "name", "description", "attributes"}
    attribute_fields = set(schema["$defs"]["CategoryAttribute"]["properties"])
    assert attribute_fields == {"name", "allowed_values"}
