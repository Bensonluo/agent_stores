"""Shopping needs through the real catalog and HTTP handlers with scripted planner inputs."""

import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.core.exceptions import ValidationError
from app.models.schemas.commerce import CatalogCategory, CatalogItem, CategoryAttribute
from app.services.commerce.catalog_constraints import CatalogNeed
from app.services.commerce.conversation import _same_shopping_needs
from app.services.commerce.fit_review import FitReview
from app.services.commerce.shopping_needs import assess_candidates, fit_rank, merge_needs
from app.services.commerce.single_item_action import carry_requirement_conflicts
from app.services.commerce.tools import _bundle_proposals
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_catalog_constraints import _catalog as _catalog
from app.tests.evaluation.test_guest_commerce_flow import ShopHttp, _boot, _chat, _turn_payload, _ui
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors

PURPOSE = {
    "category_id": "new",
    "kind": "purpose",
    "attribute": "profile",
    "evidence": "for commuting",
    "preferred": ["portable"],
    "avoid": ["stationary"],
}
CATEGORY = CatalogCategory(
    category_id="new",
    name="A new category",
    attributes=[
        CategoryAttribute(name="profile", allowed_values=["portable", "stationary", "hybrid"]),
        CategoryAttribute(name="finish", allowed_values=["satin", "matte"]),
    ],
)


def _product(profile: str | None, category_id: str = "new") -> CatalogItem:
    return CatalogItem(
        sku_id="sku",
        product_id="product",
        name="Candidate",
        category_id=category_id,
        description="",
        attributes={"profile": profile} if profile else {},
        unit_price_minor=500,
        max_order_quantity=1,
        available_quantity=1,
    )


def test_scope_and_inferred_fit_do_not_invent_hard_restrictions() -> None:
    context = {"needs": [PURPOSE]}
    items = [_product(v) for v in ["stationary", "hybrid", None, "portable"]]
    checked = assess_candidates(items, context, [CATEGORY])
    assert [i.need_checks[0].status for i in sorted(checked, key=fit_rank)] == [
        "matched",
        "unknown",
        "unknown",
        "conflict",
    ]
    assert all(i.need_checks[0].basis == "semantic" for i in checked)
    assert not any(i.requirement_conflicts or i.requirement_conditions for i in checked)
    assert not assess_candidates([_product("portable", "other")], context, [CATEGORY])[
        0
    ].need_checks
    live = carry_requirement_conflicts(checked[-1], _product("stationary"), context)
    assert live.need_checks[0].status == "conflict" and live.need_checks[0].actual == "stationary"
    assert not carry_requirement_conflicts(live, live, {"fields": {}}).need_checks
    forged = {"needs": [{**PURPOSE, "preferred": ["invented"]}]}
    assert assess_candidates(items, forged, [CATEGORY])[0].need_checks[0].status == "unknown"
    unverified = assess_candidates(items, context, [])[0]
    rechecked = carry_requirement_conflicts(unverified, unverified, context)
    assert rechecked.need_checks[0].status == "unknown"
    assert not rechecked.need_checks[0].preferred


def test_hard_status_requires_independent_literal_grounding() -> None:
    context = {"needs": [{**PURPOSE, "kind": "requirement", "evidence": "must be portable"}]}
    items = [_product("portable"), _product("stationary")]
    assert all(
        i.need_checks[0].status == "unknown" for i in assess_candidates(items, context, [CATEGORY])
    )
    checked = assess_candidates(items, context, [CATEGORY], {"profile": "portable"})
    assert [i.need_checks[0].status for i in checked] == ["matched", "conflict"]
    assert all(i.need_checks[0].basis == "literal" for i in checked)
    changed = carry_requirement_conflicts(checked[0], items[1], context)
    assert changed.requirement_conflicts[0].actual == "stationary"
    assert changed.requirement_conditions[0].allowed_values == ["portable"]
    missing = carry_requirement_conflicts(changed, _product(None), context)
    assert not missing.requirement_conflicts and missing.need_checks[0].status == "unknown"
    assert not carry_requirement_conflicts(changed, changed, {}).requirement_conditions


def test_combination_suitability_is_ranked_inside_the_budget() -> None:
    low_price = _product("stationary").model_copy(update={"sku_id": "low", "unit_price_minor": 200})
    candidates = assess_candidates(
        [low_price, _product("portable")], {"needs": [PURPOSE]}, [CATEGORY]
    )
    needs = [CatalogNeed(category_id="new", quantity=1, attributes={})]
    eligible = _bundle_proposals(candidates, needs, budget=600, existing={})
    assert [option["lines"][0]["sku_id"] for option in eligible] == ["sku", "low"]
    limited = _bundle_proposals(candidates, needs, budget=300, existing={})
    assert [option["lines"][0]["sku_id"] for option in limited] == ["low"]


def test_corrections_retractions_and_bundle_freshness() -> None:
    soft = {
        **PURPOSE,
        "kind": "preference",
        "attribute": "finish",
        "evidence": "ideally satin",
        "preferred": ["satin"],
        "avoid": [],
    }
    first: dict[str, Any] = {"fields": {}}
    merge_needs(first, {}, {"needs": [PURPOSE, soft]}, "for commuting, ideally satin")
    modified: dict[str, Any] = {"fields": {}}
    new_purpose = {**PURPOSE, "evidence": "at home", "preferred": ["stationary"], "avoid": []}
    merge_needs(modified, first, {"needs": [new_purpose]}, "Actually, at home")
    assert not _same_shopping_needs(first, modified)
    assert modified["needs"] == [new_purpose, soft]
    kept: dict[str, Any] = {"fields": {}}
    merge_needs(kept, modified, {"changes": [{"key": "budget", "value": "20"}]}, "20")
    assert _same_shopping_needs(modified, kept)
    dropped: dict[str, Any] = {}
    edit = {**soft, "remove": True, "evidence": "any finish"}
    merge_needs(dropped, kept, {"needs": [edit]}, "any finish")
    assert dropped["needs"] == [new_purpose]
    merge_needs(dropped, kept, {"clear": True}, "another task")
    assert "needs" not in dropped
    updated = {"value": "matte", "source": "explicit", "evidence": "matte"}
    corrected: dict[str, Any] = {"fields": {"preferences": updated}}
    merge_needs(corrected, kept, {"changes": [{"key": "preferences", **updated}]}, "matte")
    assert corrected["needs"] == [new_purpose]
    with pytest.raises(ValidationError):
        merge_needs(dropped, first, {"needs": [new_purpose, soft]}, "at home")
    assert "needs" not in dropped


@pytest.mark.parametrize("stream", [False, True])
async def test_audience_ranks_before_selecting_visible_models(
    shop: ShopHttp, _catalog: VirtualCatalog, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    audience = {
        "kind": "audience",
        "evidence": "给狗",
        "category_id": "pet_toys",
        "attribute": "类型",
        "preferred": ["咬咬", "漏食", "球类"],
        "avoid": ["逗猫棒"],
    }
    shop.provider.plans.extend(
        [
            {"tool": "update_shopping_context", "arguments": {"needs": [audience]}},
            {
                "tool": "search_products",
                "arguments": {
                    "query": "宠物玩具",
                    "group_by_model": True,
                    "page_size": 3,
                    "attributes": {"材质": ["橡胶"], "尺码": ["M"]},
                    "max_price": 40,
                },
            },
            None,
        ]
    )
    response = await _chat(
        client, browser, "给狗推荐橡胶材质的宠物玩具，M号，40元内。", stream=stream
    )
    payload, _ = _turn_payload(response, stream=stream)
    view = _ui(payload)
    items = next(b["items"] for b in view["blocks"] if b["type"] == "catalog")
    assert len(items) == len({i["product_id"] for i in items}) == 3
    for item in items:
        assert item["attributes"]["类型"] in audience["preferred"]
        assert item["attributes"]["材质"] == "橡胶"
        assert item["attributes"]["尺码"] == "M"
        assert item["unit_price_minor"] <= 4000
        assert item["need_checks"][0]["status"] == "matched"
        assert item["need_checks"][0]["actual"] == item["attributes"]["类型"]
        assert item["need_checks"][0]["basis"] == "semantic"


@pytest.mark.parametrize(
    "change",
    [
        {"attribute": "not in catalog"},
        {"preferred": ["invented"]},
        {"evidence": "for someone else"},
        {"kind": "requirement"},
        {"preferred": ["stationary"]},
        {"category_id": "unexpected"},
    ],
)
async def test_fit_review_is_scoped_and_bounded(change: dict[str, Any]) -> None:
    message = "Find options for commuting"
    provider = AsyncMock()
    data = {k: v for k, v in PURPOSE.items() if k != "category_id"}
    provider.generate.return_value = LLMResponse(content=json.dumps(data | change), model="test")
    review = FitReview(provider, message)
    items = [_product("portable"), _product("stationary")]
    assert await review.suggest(CATEGORY, items, None) is None
    assert await review.suggest(CATEGORY, items, None) is None
    assert review.unverified
    provider.generate.assert_awaited_once()
    provider.generate.return_value = LLMResponse(content=json.dumps(data), model="test")
    assert await FitReview(provider, message).suggest(CATEGORY, items, None) == PURPOSE
    present = FitReview(provider, message)
    assert await present.suggest(CATEGORY, items, {"needs": [PURPOSE]}) is None
    assert not present.attempted and not present.unverified


@pytest.mark.parametrize("stream", [False, True])
async def test_omitted_audience_mapping_rechecked_once(
    shop: ShopHttp, _catalog: VirtualCatalog, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    query = "给狗推荐橡胶材质的宠物玩具，M号，40元内。"
    responses = [
        {"route": "shopping", "confidence": 0.99, "reason": "intent"},
        {
            "kind": "audience",
            "evidence": "给狗",
            "attribute": "类型",
            "preferred": ["咬咬"],
            "avoid": ["逗猫棒"],
        },
    ]

    async def generate(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=json.dumps(responses.pop(0)), model="test")

    monkeypatch.setattr(shop.provider, "generate", generate)
    shop.provider.plans.extend(
        [
            {
                "tool": "search_products",
                "arguments": {
                    "query": "宠物玩具",
                    "group_by_model": True,
                    "max_price": 40,
                    "page_size": 5,
                    "attributes": {"材质": ["橡胶"], "尺码": ["M"]},
                },
            },
            None,
        ]
    )
    response = await _chat(client, browser, query, stream=stream)
    payload, text = _turn_payload(response, stream=stream)
    rows = next(b["items"] for b in _ui(payload)["blocks"] if b["type"] == "catalog")
    assert not responses
    assert rows[0]["need_checks"][0]["status"] == "matched"
    assert rows[0]["attributes"]["类型"] == "咬咬"
    assert "逗猫棒" not in text.split("购物事实")[0]
