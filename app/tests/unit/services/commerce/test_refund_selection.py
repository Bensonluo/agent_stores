"""Refund selection uses the exact owner's purchase, not the newest order."""

import json

import pytest

from app.models.schemas.commerce import CartLineSelection
from app.services.commerce.conversation import explicit_refund_orders, explicitly_declines_refund
from app.services.commerce.refund_selection import resolve_refund_target
from app.services.llm.base import LLMResponse
from app.tests.unit.services.commerce.test_refund_confirmation import (
    OWNER,
    _paid,
    _payment,
    _pending,
    _refund_operations,
)
from app.tests.unit.services.commerce.test_staged_confirmation import (
    CountingPlanner,
    CountingRouter,
    ToolLayerGatePlanner,
    _conversation,
    _session_key,
)
from app.tests.unit.services.commerce.test_staged_confirmation import shop as shop


async def test_single_paid_purchase_can_be_selected_without_an_identifier(shop):
    service, _ = shop
    paid = await _paid(service)
    result = await resolve_refund_target(service, OWNER)
    assert result.status == "selected"
    assert result.view is not None and result.view.purchase_id == paid.purchase_id


async def test_multiple_paid_purchases_require_selection_and_support_older_order(shop):
    service, _ = shop
    first = await _paid(service)
    second = await _paid(service)
    assert first.purchase_id != second.purchase_id
    assert (await resolve_refund_target(service, OWNER)).status == "ambiguous"
    target = await resolve_refund_target(service, OWNER, first.purchase_id)
    assert target.status == "selected"
    assert target.view is not None and target.view.purchase_id == first.purchase_id


async def test_explicit_foreign_or_unknown_purchase_is_unavailable(shop):
    service, _ = shop
    paid = await _paid(service)
    assert (
        await resolve_refund_target(service, OWNER + 1, paid.purchase_id)
    ).status == "unavailable"
    assert (await resolve_refund_target(service, OWNER, "not-a-purchase")).status == "unavailable"


async def test_public_order_id_selects_exact_owned_paid_purchase(shop):
    service, _ = shop
    first, second = await _paid(service), await _paid(service)
    order_id = _payment(second).order_id
    selected = await resolve_refund_target(service, OWNER, order_id)
    assert selected.status == "selected" and selected.view is not None
    assert selected.view.purchase_id == second.purchase_id
    assert (await resolve_refund_target(service, OWNER + 1, order_id)).status == "unavailable"
    assert (await service.status(OWNER, first.purchase_id)).stage == "paid"


async def test_explicit_order_number_wins_over_wrong_planner_target(shop):
    service, maker = shop
    first, second = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(
        service, maker, ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    )
    reply = await conversation.respond(OWNER, 1, key, f"申请退款，订单 {_payment(second).order_id}")
    pending = await _pending(maker)
    assert pending is not None and pending["purchase_id"] == second.purchase_id
    assert _payment(second).order_id in reply.content
    await conversation.respond(OWNER, 1, key, "确认退款")
    assert (await service.status(OWNER, first.purchase_id)).stage == "paid"
    assert (await service.status(OWNER, second.purchase_id)).stage == "refunded"


@pytest.mark.parametrize("new_target", ["o_doesnotexist", "o_first 和 o_second"])
async def test_invalid_or_multiple_explicit_order_numbers_cancel_pending_with_notice(
    shop, new_target
):
    service, maker = shop
    first, _ = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(
        service, maker, ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    )
    await conversation.respond(OWNER, 1, key, "退之前的订单")
    assert await _pending(maker) is not None
    conversation.provider = ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    reply = await conversation.respond(OWNER, 1, key, f"申请退款，订单 {new_target}")
    assert "之前待确认的退款申请已取消" in reply.content
    assert await _pending(maker) is None
    assert not await _refund_operations(maker)


@pytest.mark.parametrize(
    "message",
    [
        "请别申请退款，订单 o_123",
        "请勿退款 订单 o_123",
        "如果退款订单 o_123 会怎样",
        "订单 o_123 可以退款吗？",
        "只退其中一件订单 o_123",
        "请帮我申请其他商家订单 o_123 的退款",
        "Don't refund order o_123",
        "What is the refund policy for order o_123?",
    ],
)
def test_unsafe_or_external_request_is_not_an_explicit_refund(message):
    assert explicit_refund_orders(message) == []


def test_explicit_orders_ignore_duplicate_mentions_and_find_conflicts():
    assert explicit_refund_orders("申请退款订单o_123") == ["o_123"]
    assert len(explicit_refund_orders("申请退款 o_1 o_1 o_1 o_2")) == 2
    assert explicitly_declines_refund("撤销这次退款，同时查询订单 o_123")
    assert explicitly_declines_refund("Don't refund this order")
    assert not explicitly_declines_refund("不要取消退款")


@pytest.mark.parametrize("message", ["订单 o_fake 可以退款吗？", "订单 o_fake 可以只退一件吗？"])
async def test_model_misfire_on_question_or_partial_keeps_pending_refund(shop, message):
    service, maker = shop
    first, _ = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(
        service, maker, ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    )
    await conversation.respond(OWNER, 1, key, "退之前的订单")
    before = await _pending(maker)
    conversation.provider = ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    await conversation.respond(OWNER, 1, key, message)
    after = await _pending(maker)
    assert before is not None and after is not None and before["action_id"] == after["action_id"]
    assert not await _refund_operations(maker)


async def test_model_selects_older_paid_order_then_confirmation_refunds_only_that_order(shop):
    service, maker = shop
    first, second = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    planner = ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    conversation = _conversation(service, maker, planner)

    staged = await conversation.respond(OWNER, 1, key, "把之前那笔订单退掉")
    pending = await _pending(maker)
    assert pending is not None and pending["purchase_id"] == first.purchase_id
    assert _payment(first).order_id in staged.content
    assert not await _refund_operations(maker)
    active = await service.start(OWNER)
    cart = await service.update_cart_lines(
        OWNER, active.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=1)], active.version
    )
    assert cart.stage == "cart"
    router = CountingRouter()
    conversation.provider = router
    route = await conversation.route(OWNER, "确认退款", session_id=1)
    assert route.route == "shopping" and router.calls == 0
    confirmed = await conversation.respond(OWNER, 1, key, "确认退款")
    assert confirmed.ui is not None and confirmed.ui.purchase_id == first.purchase_id
    assert confirmed.ui.stage == "refunded"
    assert (await service.status(OWNER, second.purchase_id)).stage == "paid"
    assert (await service.status(OWNER, cart.purchase_id)).stage == "cart"
    assert len(await _refund_operations(maker, first.purchase_id)) == 1


async def test_unspecified_refund_with_multiple_paid_orders_asks_for_selection(shop):
    service, maker = shop
    first = await _paid(service)
    second = await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(service, maker, CountingPlanner())
    reply = await conversation.respond(OWNER, 1, key, "我要退款")
    assert "多个已支付订单" in reply.content
    assert _payment(first).order_id in reply.content
    assert _payment(second).order_id in reply.content
    assert "¥304.00" in reply.content
    assert "1. " in reply.content and "2. " in reply.content
    assert "× 1" in reply.content
    assert await _pending(maker) is None
    assert not await _refund_operations(maker)


async def test_sole_order_refund_survives_starting_another_cart(shop):
    service, maker = shop
    paid = await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(service, maker, CountingPlanner())
    staged = await conversation.respond(OWNER, 1, key, "我要退款")
    assert _payment(paid).order_id in staged.content
    pending = await _pending(maker)
    assert pending is not None and pending["purchase_id"] == paid.purchase_id

    other = await service.start(OWNER)
    cart = await service.update_cart_lines(
        OWNER, other.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=1)], other.version
    )
    assert cart.stage == "cart"
    result = await conversation.respond(OWNER, 1, key, "确认退款")
    assert result.ui is not None and result.ui.purchase_id == paid.purchase_id
    assert result.ui.stage == "refunded"
    assert (await service.status(OWNER, cart.purchase_id)).stage == "cart"


async def test_order_selection_context_reaches_router_without_forcing_policy_questions(shop):
    service, maker = shop
    first, second = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(service, maker, CountingPlanner())
    await conversation.respond(OWNER, 1, key, "我要退款")

    class ContextRouter:
        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []

        async def generate(self, messages, **kwargs):
            payload = json.loads(messages[-1].content)
            self.payloads.append(payload)
            route = "support" if payload["message"] == "退货政策是什么" else "shopping"
            return LLMResponse(
                content=json.dumps({"route": route, "confidence": 0.9}), model="stub"
            )

    router = ContextRouter()
    conversation.provider = router
    selected = await conversation.route(OWNER, "退第一笔", session_id=1)
    assert selected.route == "shopping"
    history = router.payloads[-1]["recent_conversation"]
    assert _payment(first).order_id in str(history)
    assert _payment(second).order_id in str(history)
    policy = await conversation.route(OWNER, "退货政策是什么", session_id=1)
    assert policy.route == "support"
    await conversation.route(OWNER, "你好", session_id=99)
    assert router.payloads[-1]["recent_conversation"] == []


async def test_failed_confirmation_message_persistence_leaves_no_pending_refund(shop, monkeypatch):
    service, maker = shop
    await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(service, maker, CountingPlanner())

    async def not_saved(*args, **kwargs):
        return None

    monkeypatch.setattr(conversation.persister, "persist_turn", not_saved)
    reply = await conversation.respond(OWNER, 1, key, "我要退款")
    assert "未能保存" in reply.content
    assert await _pending(maker) is None
    assert not await _refund_operations(maker)


async def test_new_ambiguous_refund_request_clears_previous_pending_authorization(shop):
    service, maker = shop
    first, _ = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(
        service, maker, ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    )
    await conversation.respond(OWNER, 1, key, "退之前的订单")
    assert await _pending(maker) is not None
    reply = await conversation.respond(OWNER, 1, key, "我要退款")
    assert "多个已支付订单" in reply.content
    assert await _pending(maker) is None
    await conversation.respond(OWNER, 1, key, "确认退款")
    assert not await _refund_operations(maker)


async def test_invalid_new_target_does_not_leave_previous_refund_pending(shop):
    service, maker = shop
    first, _ = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(
        service, maker, ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    )
    await conversation.respond(OWNER, 1, key, "退之前的订单")
    assert await _pending(maker) is not None
    conversation.provider = ToolLayerGatePlanner("refund_order", {"purchase_id": "not-found"})
    await conversation.respond(OWNER, 1, key, "退另一笔订单")
    assert await _pending(maker) is None
    assert not await _refund_operations(maker)


@pytest.mark.parametrize("payment_pending", [False, True])
async def test_bare_confirmation_asks_which_action_when_order_and_refund_are_pending(
    shop, payment_pending
):
    service, maker = shop
    first, _ = await _paid(service), await _paid(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(
        service, maker, ToolLayerGatePlanner("refund_order", {"purchase_id": first.purchase_id})
    )
    await conversation.respond(OWNER, 1, key, "退之前的订单")
    active = await service.start(OWNER)
    cart = await service.update_cart_lines(
        OWNER, active.purchase_id, [CartLineSelection(sku_id="ANC-02", quantity=1)], active.version
    )
    current = await service.prepare_checkout(OWNER, cart.purchase_id, cart.version)
    if payment_pending:
        current = await service.commit_checkout(OWNER, current.purchase_id, current.version)
    reply = await conversation.respond(OWNER, 1, key, "确认")
    assert "明确确认退款" in reply.content
    assert await _pending(maker) is not None
    assert (await service.status(OWNER, current.purchase_id)).stage == current.stage
    assert not await _refund_operations(maker)
    confirmed = await conversation.respond(OWNER, 1, key, "确认退款")
    assert confirmed.ui is not None and confirmed.ui.stage == "refunded"
    assert confirmed.ui.purchase_id == first.purchase_id
