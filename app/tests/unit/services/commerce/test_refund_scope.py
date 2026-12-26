"""Refund scope is model-classified and never widened to a full order."""

import json

import pytest

from app.models.schemas.commerce import CartLineSelection
from app.services.llm.base import LLMResponse
from app.tests.unit.services.commerce.test_refund_confirmation import (
    OWNER,
    _paid,
    _pending,
    _refund_operations,
)
from app.tests.unit.services.commerce.test_staged_confirmation import (
    CountingPlanner,
    ToolLayerGatePlanner,
    _conversation,
    _session_key,
)
from app.tests.unit.services.commerce.test_staged_confirmation import (
    shop as shop,
)


class ScopeRouter:
    def __init__(self, route: str, scope: str) -> None:
        self.route, self.scope = route, scope

    async def generate(self, messages, **kwargs):
        return LLMResponse(
            content=json.dumps(
                {
                    "route": self.route,
                    "confidence": 0.9,
                    "refund_scope": self.scope,
                }
            ),
            model="test",
        )


async def test_unspecified_scope_for_multiple_items_requires_clarification(shop):
    service, maker = shop
    view = await service.start(OWNER)
    view = await service.update_cart_lines(
        OWNER, view.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=2)], view.version
    )
    view = await service.prepare_checkout(OWNER, view.purchase_id, view.version)
    view = await service.commit_checkout(OWNER, view.purchase_id, view.version)
    await service.mock_pay(OWNER, view.purchase_id, view.version)
    key = await _session_key(maker, 1)
    reply = await _conversation(service, maker, CountingPlanner()).respond(
        OWNER, 1, key, "我要退款"
    )
    assert "退整单" in reply.content
    assert await _pending(maker) is None
    assert not await _refund_operations(maker)


@pytest.mark.parametrize("message", ["只退键盘", "refund only the keyboard", "只退一个"])
async def test_model_selected_partial_refund_never_stages_full_order(shop, message):
    service, maker = shop
    paid = await _paid(service)
    key = await _session_key(maker, 1)
    planner = ToolLayerGatePlanner(
        "refund_order",
        {
            "purchase_id": paid.purchase_id,
            "refund_scope": "partial",
        },
    )
    reply = await _conversation(service, maker, planner).respond(OWNER, 1, key, message)
    assert "整单" in reply.content or "full-order" in reply.content
    assert await _pending(maker) is None
    assert not await _refund_operations(maker)


@pytest.mark.parametrize("scope", ["partial", "unknown"])
async def test_scope_change_or_unknown_clears_old_confirmation(shop, scope):
    service, maker = shop
    paid = await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(service, maker, CountingPlanner())
    await conversation.respond(OWNER, 1, key, "我要退款")
    assert await _pending(maker) is not None
    conversation.provider = ScopeRouter("support", scope)
    decision = await conversation.route(OWNER, "改一下，只退键盘", session_id=1)
    assert decision.route == "shopping"
    assert decision.refund_scope == scope
    await conversation.respond(OWNER, 1, key, "改一下，只退键盘", refund_scope=scope)
    assert await _pending(maker) is None
    await conversation.respond(OWNER, 1, key, "确认退款")
    assert (await service.status(OWNER, paid.purchase_id)).stage == "paid"
    assert not await _refund_operations(maker)


async def test_policy_question_keeps_pending_refund(shop):
    service, maker = shop
    await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(service, maker, CountingPlanner())
    await conversation.respond(OWNER, 1, key, "我要退款")
    before = await _pending(maker)
    conversation.provider = ScopeRouter("support", "other")
    decision = await conversation.route(OWNER, "退货运费谁承担", session_id=1)
    assert decision.route == "support"
    assert await _pending(maker) == before
