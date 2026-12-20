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
from collections.abc import AsyncIterator, Iterator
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
from app.models.schemas.commerce import CatalogBlock, CatalogTaxonomy, CommerceView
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


async def test_model_overview_uses_bounded_provider_window_and_preserves_raw_paging(shop):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()
    calls = []

    async def search(_owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None):
        calls.append((page_size, page_token, filters))
        return catalog.search(query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token)

    service.port.search_products = search
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    result = await registry.execute("commerce:search_products", {
        "query": "耳机", "attributes": {"降噪": ["主动降噪"]},
        "max_price": 400, "group_by_model": True,
    }, user_id=1)
    assert result.success
    overview = next(b for b in views[-1].blocks if isinstance(b, CatalogBlock))
    assert calls[0][0] == 20
    assert len(overview.items) == 5
    assert len({item.product_id for item in overview.items}) == 5
    assert {item.attributes["类型"] for item in overview.items} == {"入耳式", "头戴式"}
    assert all(item.attributes["降噪"] == "主动降噪" and item.unit_price_minor <= 40000 for item in overview.items)
    assert overview.next_page_token is None
    raw_views: list[CommerceView] = []
    raw = create_commerce_tools(service, 1, raw_views, None)
    result = await raw.execute("commerce:search_products", {
        "query": "耳机", "attributes": {"降噪": ["主动降噪"], "颜色": ["白色"]},
        "page_size": 5,
    }, user_id=1)
    assert result.success
    page = next(b for b in raw_views[-1].blocks if isinstance(b, CatalogBlock))
    assert calls[-1][0] == 5
    assert all(item.attributes["颜色"] == "白色" for item in page.items)
    assert page.next_page_token is not None


async def test_explicit_required_attributes_rank_without_excluding_candidates(shop):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()

    async def search(_owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None):
        return catalog.search(query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token)

    service.port.search_products = search
    views: list[CommerceView] = []
    async def context():
        return {"fields": {"must_have": {"source": "explicit", "evidence": "主动降噪"}}}

    registry = create_commerce_tools(service, 1, views, None, user_message="请推荐主动降噪耳机", shopping_context_reader=context)
    result = await registry.execute("commerce:search_products", {
        "query": "耳机", "page_size": 5,
        "required_attributes": {"evidence": "主动降噪", "attributes": {"降噪": ["主动降噪"]}},
    }, user_id=1)
    assert result.success
    items = next(b for b in views[-1].blocks if isinstance(b, CatalogBlock)).items
    original = catalog.search(query="耳机", page_size=5).items
    assert {item.sku_id for item in items} == {item.sku_id for item in original}
    assert [item.attributes["降噪"] for item in items] == sorted(
        [item.attributes["降噪"] for item in original], key=lambda value: value != "主动降噪"
    )


def test_required_ranking_preserves_unknowns_and_requires_current_evidence():
    from app.models.schemas.commerce import CatalogItem
    from app.services.commerce.tools import _rank_required_attributes

    def product(sku, attrs):
        return CatalogItem(product_id=sku, sku_id=sku, name=sku, description="", attributes=attrs,
                           unit_price_minor=100, available_quantity=1, max_order_quantity=1)

    items = [product("mismatch", {"size": "L"}), product("unknown", {}), product("match", {"size": "M"})]
    requirement = {"evidence": "中号", "attributes": {"size": ["M"]}}
    context = {"fields": {"must_have": {"source": "explicit", "evidence": "中号"}}}
    assert [item.sku_id for item in _rank_required_attributes(items, requirement, "我要中号", context)] == ["match", "unknown", "mismatch"]
    assert _rank_required_attributes(items, requirement, "我要大号", context) == items
    assert _rank_required_attributes(items, requirement, None, context) == items
    assert _rank_required_attributes(items, requirement, "我要中号", {"fields": {"preferences": {"source": "explicit", "evidence": "中号"}}}) == items
    assert _rank_required_attributes(items, requirement, "我要中号", {"fields": {"must_have": {"source": "inferred", "evidence": "中号"}}}) == items


async def test_grouped_overview_rejects_raw_pagination_token(shop):
    service, _maker = shop
    registry = create_commerce_tools(service, 1, [], None)
    result = await registry.execute("commerce:search_products", {
        "query": "耳机", "group_by_model": True, "page_token": "5",
    }, user_id=1)
    assert not result.success


async def test_grouped_multiple_searches_keep_bounded_distinct_representatives(shop):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()

    async def search(_owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None):
        return catalog.search(query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token)

    service.port.search_products = search
    views: list[CommerceView] = []
    registry = create_commerce_tools(service, 1, views, None)
    for query in ("耳机", "机械键盘"):
        result = await registry.execute(
            "commerce:search_products", {"query": query, "group_by_model": True}, user_id=1,
        )
        assert result.success
    shown = next(block for block in views[-1].blocks if isinstance(block, CatalogBlock))
    assert len(shown.items) == 5
    assert len({item.product_id for item in shown.items}) == 5
    assert any("耳机" in item.name for item in shown.items)
    assert any("键盘" in item.name for item in shown.items)


async def test_unfiltered_out_of_stock_search_returns_in_stock_alternative(shop, monkeypatch):
    from app.models.schemas.commerce import CatalogItem, CatalogPage

    service, _maker = shop
    base = CatalogItem(product_id="p1", sku_id="s1", name="Unavailable", description="", attributes={},
                       unit_price_minor=100, available_quantity=0, max_order_quantity=1)
    alternative = base.model_copy(update={"sku_id": "s2", "available_quantity": 5})

    async def search(_owner, _query, *, filters=None, **_kwargs):
        item = alternative if filters and filters.in_stock else base
        return CatalogPage(items=[item], total_estimate=1)

    monkeypatch.setattr(service.port, "search_products", search)
    views = []
    registry = create_commerce_tools(service, 1, views, None)
    result = await registry.execute("commerce:search_products", {"query": "example", "page_size": 1}, user_id=1)
    assert result.success
    blocks = [b for b in views[-1].blocks if isinstance(b, CatalogBlock)]
    assert [block.items[0].sku_id for block in blocks] == ["s1", "s2"]


async def test_same_query_updated_color_filter_replaces_prior_candidates(shop, monkeypatch):
    from app.commerce_provider.catalog import VirtualCatalog

    service, _maker = shop
    catalog = VirtualCatalog()

    async def search(_owner, query, *, filters=None, sort="relevance", page_size=10, page_token=None):
        return catalog.search(query=query, filters=filters, sort=sort, page_size=page_size, page_token=page_token)

    monkeypatch.setattr(service.port, "search_products", search)
    views = []
    registry = create_commerce_tools(service, 1, views, None)
    for color in ("黑色", "白色"):
        result = await registry.execute("commerce:search_products", {
            "query": "耳机", "attributes": {"颜色": [color]}, "group_by_model": True,
        }, user_id=1)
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
