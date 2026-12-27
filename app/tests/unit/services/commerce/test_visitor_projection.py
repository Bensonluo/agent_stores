"""Checks at the boundary between planner suggestions and authoritative facts."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from app.models.schemas.commerce import CatalogBlock, CommerceView, ProductComparison
from app.services.commerce.bundles import checked_advice
from app.services.commerce.capabilities import public_capability_overview
from app.services.commerce.conversation import CommerceConversation
from app.services.dialogue.tools import ToolRegistry
from app.tests.unit.services.commerce.test_bundle_preview import item
from app.tests.unit.services.commerce.test_watch_preference_wiring import (
    OWNER,
    SESSION_ID,
    RecordingPlanner,
    make_conversation,
)


@pytest.mark.parametrize("english", [True, False])
def test_overview_discloses_virtual_assistant(english: bool) -> None:
    answer = public_capability_overview(english=english)
    assert ("AI assistant" if english else "AI 助手") in answer


def test_recommendation_does_not_echo_stale_sku_with_same_price() -> None:
    view = CommerceView(
        purchase_id="read",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=[item("SKU-1234", 17200)])],
    )
    assert checked_advice("SKU-1234 ¥172", view, english=False) == "SKU-1234 ¥172"
    revised = checked_advice("SKU-1233 ¥172", view, english=False)
    assert "SKU-1233" not in revised and "SKU-1234" in revised


def test_comparison_summary_only_uses_selected_pair() -> None:
    items = [item(f"SKU-100{i}", price) for i, price in enumerate((1000, 1800, 3500, 3900))]
    comparison = ProductComparison.model_validate(
        {
            "items": [
                {
                    "sku_id": i.sku_id,
                    "name": i.name,
                    "unit_price_minor": i.unit_price_minor,
                    "attributes": [],
                    "unknown": [],
                }
                for i in items[2:]
            ]
        }
    )
    view = CommerceView(
        purchase_id="read",
        version=1,
        stage="shopping",
        snapshot_at=datetime.now(UTC),
        blocks=[CatalogBlock(items=items)],
        comparison=comparison,
    )
    for text in ("SKU-1001", "¥10 and ¥18", "¥88"):
        checked = checked_advice(text, view, english=True)
        assert "¥4" in checked and text not in checked
    assert checked_advice("¥35 and ¥39", view, english=True) == "¥35 and ¥39"


async def test_product_features_cannot_create_a_policy_gate() -> None:
    conversation, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        registry = ToolRegistry()
        conversation._register_shopping_context_tools(registry, OWNER, SESSION_ID, "I need 32 GB.")
        tool = registry.get_tool_by_name("commerce_update_shopping_context")
        assert tool is not None
        await tool.handler(
            {
                "policy_requirement": "32 GB",
                "changes": [
                    {
                        "key": "must_have",
                        "source": "explicit",
                        "value": "32 GB",
                        "evidence": "32 GB",
                    }
                ],
            }
        )
        context = await conversation._shopping_context(OWNER, SESSION_ID)
        assert (
            "policy_requirement" not in context
            and context["fields"]["must_have"]["value"] == "32 GB"
        )
    finally:
        await engine.dispose()


async def test_degraded_catalog_discovery_requires_verb_and_category(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.tests.unit.services.commerce.test_conversation_routing_fallback import RouterStub

    conversation, _, _, engine = await make_conversation(RecordingPlanner(script=[]))
    try:
        assert isinstance(conversation, CommerceConversation)
        conversation.provider = RouterStub(error=RuntimeError("down"))
        category = Mock()
        category.name = "展示样品"
        discover = AsyncMock(return_value=Mock(categories=[category]))
        monkeypatch.setattr(conversation.purchases, "discover_catalog", discover)
        for message, lane in [
            ("找适合室外使用的展示样品", "shopping"),
            ("帮我找个话题", "support"),
            ("展示样品该如何退货？", "support"),
            ("展示样品这个词怎么读？", "support"),
        ]:
            decision = await conversation.route(OWNER, message)
            assert decision.fallback and decision.route == lane
    finally:
        await engine.dispose()
