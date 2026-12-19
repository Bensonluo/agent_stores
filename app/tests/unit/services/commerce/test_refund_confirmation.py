"""Commerce refunds require a durable, order-bound, one-time confirmation.

The planner may understand and stage a refund request, but neither a request
nor a model-authored tool call is authorization to move money. These tests use
only the in-memory SQL provider; no model or network call participates.
"""

import time
from typing import Any

import pytest
from sqlalchemy import select, update

from app.config.settings import settings
from app.models.database.commerce import PurchaseOperation
from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection, CommerceView, PaymentBlock
from app.services.commerce.mock_port import MockCommercePort
from app.services.commerce.refund_confirmation import PendingRefund
from app.services.commerce.service import PurchaseService
from app.services.commerce.tools import create_commerce_tools
from app.services.dialogue.tools import TIER_FINANCIAL
from app.tests.unit.services.commerce.test_staged_confirmation import (
    CountingPlanner,
    CountingRouter,
    ToolLayerGatePlanner,
    _conversation,
    _session_key,
)
from app.tests.unit.services.commerce.test_staged_confirmation import shop as shop

OWNER = 1
PENDING_KEY = "commerce_pending_refund"


async def _paid(service: PurchaseService) -> CommerceView:
    view = await service.start(OWNER)
    view = await service.update_cart_lines(
        OWNER,
        view.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=1)],
        view.version,
    )
    view = await service.prepare_checkout(OWNER, view.purchase_id, view.version)
    view = await service.commit_checkout(OWNER, view.purchase_id, view.version)
    view = await service.mock_pay(OWNER, view.purchase_id, view.version)
    assert view.stage == "paid"
    return view


def _payment(view: CommerceView) -> PaymentBlock:
    return next(block for block in view.blocks if isinstance(block, PaymentBlock))


async def _pending(maker, session_id: int = 1) -> dict[str, Any] | None:
    async with maker() as db:
        metadata = await db.scalar(
            select(ChatSession.session_metadata).where(ChatSession.id == session_id)
        )
    value = (metadata or {}).get(PENDING_KEY)
    return value if isinstance(value, dict) else None


async def _refund_operations(maker, purchase_id: str | None = None) -> list[PurchaseOperation]:
    async with maker() as db:
        statement = select(PurchaseOperation).where(PurchaseOperation.kind == "refund")
        if purchase_id is not None:
            statement = statement.where(PurchaseOperation.purchase_id == purchase_id)
        return list((await db.scalars(statement)).all())


async def _stage(talk, service: PurchaseService, maker, message: str = "我要退款"):
    paid = await _paid(service)
    key = await _session_key(maker, 1)
    reply = await talk.respond(OWNER, 1, key, message)
    assert reply.ui is not None and reply.ui.stage == "paid"
    assert await _refund_operations(maker, paid.purchase_id) == []
    pending = await _pending(maker)
    assert pending is not None
    return paid, key, reply


async def test_english_refund_prompt_identifies_simulated_order_items(shop) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    paid, _, reply = await _stage(talk, service, maker, "I want a refund")
    assert _payment(paid).order_id in reply.content
    assert "simulated refund" in reply.content
    assert "No real funds move" in reply.content
    assert "Items:" in reply.content and "× 1" in reply.content


async def test_refund_tool_is_financial_and_rejects_unconfirmed_execution(shop) -> None:
    service, maker = shop
    paid = await _paid(service)
    registry = create_commerce_tools(service, OWNER, [], paid, user_message="我要退款")
    tool = registry.get_tool_by_name("commerce_refund_order")
    assert tool is not None
    assert tool.requires_confirmation is True
    assert tool.risk_tier == TIER_FINANCIAL

    result = await registry.execute(
        "commerce:refund_order", {}, user_id=OWNER, session_id=None, language=None
    )

    assert result.success is False
    assert result.execution_status == "confirmation_required"
    assert (await service.status(OWNER, paid.purchase_id)).stage == "paid"
    assert await _refund_operations(maker, paid.purchase_id) == []


@pytest.mark.parametrize("confirmation", ["确认退款", "确认", "confirm refund"])
async def test_request_stages_and_only_a_fresh_confirmation_executes(
    shop, confirmation: str
) -> None:
    service, maker = shop
    planner = CountingPlanner()
    talk = _conversation(service, maker, planner)
    paid, key, staged = await _stage(talk, service, maker)

    assert planner.calls == 0
    assert _payment(paid).order_id in staged.content
    assert f"¥{_payment(paid).total_minor / 100:.2f}" in staged.content
    assert "模拟退款" in staged.content
    assert "不会发生真实资金流动" in staged.content
    assert "商品：" in staged.content and "× 1" in staged.content
    pending = await _pending(maker)
    assert pending is not None
    assert pending["purchase_id"] == paid.purchase_id
    assert pending["purchase_version"] == paid.version
    assert pending["order_id"] == _payment(paid).order_id
    assert pending["payment_id"] == _payment(paid).payment_id

    confirmed = await talk.respond(OWNER, 1, key, confirmation)

    assert confirmed.ui is not None and confirmed.ui.stage == "refunded"
    assert len(await _refund_operations(maker, paid.purchase_id)) == 1
    assert await _pending(maker) is None
    assert planner.calls == 0


async def test_english_request_gets_an_english_confirmation_and_executes_once(shop) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    _paid_view, key, staged = await _stage(talk, service, maker, "I want a refund")

    assert "confirm refund" in staged.content
    assert "确认退款" not in staged.content

    confirmed = await talk.respond(OWNER, 1, key, "confirm refund")
    assert confirmed.ui is not None and confirmed.ui.stage == "refunded"
    assert "refunded in full" in confirmed.content


async def test_confirmation_without_a_pending_request_cannot_execute(shop) -> None:
    service, maker = shop
    paid = await _paid(service)
    key = await _session_key(maker, 1)
    planner = ToolLayerGatePlanner("refund_order")
    talk = _conversation(service, maker, planner)

    reply = await talk.respond(OWNER, 1, key, "确认退款")

    assert planner.calls == 0
    assert "没有待确认的退款申请" in reply.content
    assert reply.ui is not None and reply.ui.stage == "paid"
    assert await _refund_operations(maker, paid.purchase_id) == []


async def test_cancel_consumes_the_pending_request_without_refunding(shop) -> None:
    service, maker = shop
    planner = CountingPlanner()
    talk = _conversation(service, maker, planner)
    paid, key, _staged = await _stage(talk, service, maker)

    cancelled = await talk.respond(OWNER, 1, key, "取消")
    assert "已取消退款申请" in cancelled.content
    assert await _pending(maker) is None
    assert await _refund_operations(maker, paid.purchase_id) == []

    later = await talk.respond(OWNER, 1, key, "确认退款")
    assert later.ui is not None and later.ui.stage == "paid"
    assert await _refund_operations(maker, paid.purchase_id) == []


async def test_expired_confirmation_is_consumed_without_refunding(shop) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    paid, key, _staged = await _stage(talk, service, maker)
    async with maker() as db:
        pending = await _pending(maker)
        assert pending is not None
        expired = {**pending, "staged_at": time.time() - settings.CONFIRMATION_TTL_SECONDS - 1}
        metadata = dict((await db.get(ChatSession, 1)).session_metadata or {})
        await db.execute(
            update(ChatSession)
            .where(ChatSession.id == 1)
            .values(session_metadata={**metadata, PENDING_KEY: expired})
        )
        await db.commit()

    reply = await talk.respond(OWNER, 1, key, "确认退款")

    assert "超时失效" in reply.content
    assert reply.ui is not None and reply.ui.stage == "paid"
    assert await _pending(maker) is None
    assert await _refund_operations(maker, paid.purchase_id) == []


async def test_a_pending_confirmation_cannot_be_used_for_another_order(shop) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    first, key, _staged = await _stage(talk, service, maker)
    second = await _paid(service)

    refused = await talk.respond(OWNER, 1, key, "确认退款")

    assert "状态已变化" in refused.content
    assert (await service.status(OWNER, first.purchase_id)).stage == "paid"
    assert (await service.status(OWNER, second.purchase_id)).stage == "paid"
    assert await _pending(maker) is None
    assert await _refund_operations(maker) == []

    ambiguous = await talk.respond(OWNER, 1, key, "我要退款")
    assert "多个已支付订单" in ambiguous.content
    assert await _pending(maker) is None
    assert (await service.status(OWNER, second.purchase_id)).stage == "paid"
    assert (await service.status(OWNER, first.purchase_id)).stage == "paid"


async def test_confirmation_is_scoped_to_the_conversation_that_staged_it(shop) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    paid, _key, _staged = await _stage(talk, service, maker)
    other_key = await _session_key(maker, 2)

    reply = await talk.respond(OWNER, 2, other_key, "确认退款")

    assert reply.ui is not None and reply.ui.stage == "paid"
    assert await _refund_operations(maker, paid.purchase_id) == []
    assert await _pending(maker, 1) is not None


async def test_planner_refund_call_is_converted_to_durable_staging(shop) -> None:
    service, maker = shop
    paid = await _paid(service)
    key = await _session_key(maker, 1)
    planner = ToolLayerGatePlanner("refund_order")
    talk = _conversation(service, maker, planner)

    reply = await talk.respond(OWNER, 1, key, "这单不合适，办理退货")

    assert planner.calls == 1
    assert reply.ui is not None and reply.ui.stage == "paid"
    assert "确认退款" in reply.content
    assert "Irreversible: call it ONLY" not in reply.content
    assert await _refund_operations(maker, paid.purchase_id) == []
    pending = await _pending(maker)
    assert pending is not None
    assert pending["purchase_id"] == paid.purchase_id

    confirmed = await talk.respond(OWNER, 1, key, "确认退款")
    assert confirmed.ui is not None and confirmed.ui.stage == "refunded"
    assert len(await _refund_operations(maker, paid.purchase_id)) == 1


async def test_only_the_exact_pending_action_can_be_consumed(shop) -> None:
    service, maker = shop
    paid = await _paid(service)
    await _session_key(maker, 1)
    talk = _conversation(service, maker, CountingPlanner())
    store = talk.refund_confirmations
    first = PendingRefund.for_view(paid, now=time.time())
    second = PendingRefund.for_view(paid, now=time.time())
    await store.stage(OWNER, 1, first)
    await store.stage(OWNER, 1, second)

    assert await store.clear(OWNER, 1, first.action_id) is False
    current = await store.load(OWNER, 1)
    assert current is not None and current.action_id == second.action_id
    assert await store.clear(OWNER, 1, second.action_id) is True
    assert await store.load(OWNER, 1) is None


async def test_refund_is_not_dispatched_if_confirmation_consumption_fails(
    shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    paid, key, _staged = await _stage(talk, service, maker)

    async def consumption_failed(owner: int, session_id: int, action_id: str) -> bool:
        del owner, session_id, action_id
        return False

    monkeypatch.setattr(talk.refund_confirmations, "clear", consumption_failed)
    reply = await talk.respond(OWNER, 1, key, "确认退款")

    assert "状态已变化" in reply.content
    assert reply.ui is not None and reply.ui.stage == "paid"
    assert await _refund_operations(maker, paid.purchase_id) == []


async def test_planner_cannot_stage_or_execute_a_refund_without_a_paid_order(shop) -> None:
    service, maker = shop
    shopping = await service.start(OWNER)
    key = await _session_key(maker, 1)
    planner = ToolLayerGatePlanner("refund_order")
    talk = _conversation(service, maker, planner)

    reply = await talk.respond(OWNER, 1, key, "这单不合适，办理退货")

    assert planner.calls == 1
    assert reply.ui is not None and reply.ui.stage == shopping.stage == "shopping"
    assert "只有当前已支付" in reply.content
    assert await _pending(maker) is None
    assert await _refund_operations(maker, shopping.purchase_id) == []


async def test_failed_staging_persistence_leaves_no_executable_confirmation(
    shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    paid = await _paid(service)
    key = await _session_key(maker, 1)

    async def persistence_failed(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("persist failed")

    monkeypatch.setattr(talk.persister, "persist_turn", persistence_failed)
    with pytest.raises(RuntimeError, match="persist failed"):
        await talk.respond(OWNER, 1, key, "我要退款")

    assert await _pending(maker) is None
    assert await _refund_operations(maker, paid.purchase_id) == []


async def test_failure_before_the_staging_reply_leaves_no_executable_confirmation(
    shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    paid = await _paid(service)
    key = await _session_key(maker, 1)

    async def visitor_lookup_failed(owner: int) -> str | None:
        del owner
        raise RuntimeError("visitor lookup failed")

    monkeypatch.setattr(talk.price_watches, "visitor_id_for", visitor_lookup_failed)
    with pytest.raises(RuntimeError, match="visitor lookup failed"):
        await talk.respond(OWNER, 1, key, "我要退款")

    assert await _pending(maker) is None
    assert await _refund_operations(maker, paid.purchase_id) == []


async def test_unknown_consumes_confirmation_and_reconciles_without_resubmitting(shop) -> None:
    service, maker = shop
    planner = CountingPlanner()
    talk = _conversation(service, maker, planner)
    paid, key, _staged = await _stage(talk, service, maker)
    port = service.port
    assert isinstance(port, MockCommercePort)
    port.fail_next("refund", mode="accepted_timeout")

    attempted = await talk.respond(OWNER, 1, key, "确认退款")

    assert attempted.ui is not None and attempted.ui.stage == "unknown"
    assert await _pending(maker) is None
    assert len(await _refund_operations(maker, paid.purchase_id)) == 1

    reconciled = await service.status(OWNER, paid.purchase_id)
    assert reconciled.stage == "refunded"
    assert len(await _refund_operations(maker, paid.purchase_id)) == 1


async def test_provider_rejection_requires_a_fresh_request_and_confirmation(shop) -> None:
    service, maker = shop
    talk = _conversation(service, maker, CountingPlanner())
    paid, key, _staged = await _stage(talk, service, maker)
    port = service.port
    assert isinstance(port, MockCommercePort)
    port.fail_next("refund", mode="reject")

    rejected = await talk.respond(OWNER, 1, key, "确认退款")

    assert rejected.ui is not None and rejected.ui.stage == "paid"
    assert await _pending(maker) is None
    assert len(await _refund_operations(maker, paid.purchase_id)) == 1

    await talk.respond(OWNER, 1, key, "确认退款")
    assert len(await _refund_operations(maker, paid.purchase_id)) == 1

    await talk.respond(OWNER, 1, key, "我要退款")
    refunded = await talk.respond(OWNER, 1, key, "确认退款")
    assert refunded.ui is not None and refunded.ui.stage == "refunded"
    assert len(await _refund_operations(maker, paid.purchase_id)) == 2


async def test_refund_request_and_pending_confirmation_skip_the_router(shop) -> None:
    service, maker = shop
    router = CountingRouter()
    talk = _conversation(service, maker, router)

    paid = await _paid(service)
    requested = await talk.route(OWNER, "我要退款")
    assert requested.route == "shopping"
    assert requested.reason == "staged refund request"
    assert router.calls == 0

    key = await _session_key(maker, 1)
    await talk.respond(OWNER, 1, key, "我要退款")
    pending = await talk.route(OWNER, "确认退款", session_id=1)
    assert pending.route == "shopping"
    assert pending.reason == "staged refund confirmation"
    assert router.calls == 0
    assert await _refund_operations(maker, paid.purchase_id) == []

    async def support_pending() -> bool:
        return True

    support = await talk.route(
        OWNER,
        "确认退款",
        session_id=1,
        support_task_pending=support_pending,
    )
    assert support.route == "support"


async def test_refund_questions_neither_stage_nor_execute(shop) -> None:
    service, maker = shop
    paid = await _paid(service)
    key = await _session_key(maker, 1)
    planner = CountingPlanner()
    talk = _conversation(service, maker, planner)

    reply = await talk.respond(OWNER, 1, key, "退款要收费吗？")

    assert planner.calls == 1
    assert reply.ui is not None and reply.ui.stage == "paid"
    assert await _pending(maker) is None
    assert await _refund_operations(maker, paid.purchase_id) == []
