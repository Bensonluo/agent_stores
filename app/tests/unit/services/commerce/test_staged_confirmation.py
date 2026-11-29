"""Server-side staged-transaction confirmation for the shopping lane.

Contract (red until the product changes):

- At ``quoted`` / ``awaiting_payment`` a turn that is an acknowledgement and
  nothing else (the support lane's own vocabulary) — or one of the stage's
  own phrases under politeness padding and tail particles — executes the
  staged step server-side: the router LLM is skipped in ``route()`` and the
  planner LLM is skipped in ``respond()``. The reply is the provider facts
  projection with its next-step guidance, never model prose.
- A service refusal (expired quote, changed content, version conflict)
  falls back to the planner path unchanged — the provider's own state is
  surfaced by the agent, exactly as before this step existed.
- Everything else — questions, negations, cancels, status queries, longer
  sentences, stage-mismatched vocabulary — is NOT a confirmation here:
  routing and the planner decide exactly as before. The tables replace LLM
  guesswork on the unambiguous headwords; they never widen the gate.

Live background (2026-11-30): a bare "确认" after a quote sometimes read as
a status query ("结果未确认") or dropped the visitor back to the cart,
because both confirmation tools are zero-arg and the planner chose them
from their descriptions alone.
"""

from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.exceptions import ConflictError
from app.models.database.base import Base
from app.models.database.message import Message
from app.models.database.session import ChatSession
from app.models.database.user import User
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import CartLineSelection
from app.services.chat.coordination import SessionCoordinator
from app.services.chat.persistence import ChatMessagePersister
from app.services.commerce.conversation import (
    CommerceConversation,
    staged_transaction_confirmation,
)
from app.services.commerce.mock_port import MockCommercePort
from app.services.commerce.service import PurchaseService
from app.services.llm.base import LLMMessage, LLMResponse

OWNER = 1


# ── The word tables ────────────────────────────────────────────────────────


class TestDetector:
    """Which turns count as the staged confirmation, per stage."""

    @pytest.mark.parametrize(
        "message",
        [
            "确认",
            "好的",
            "是的",
            "没错",
            "没问题",
            "可以",
            "ok",
            "confirm",
            "确认下单",
            "确认订单",
            "我要下单",
            "帮我下单",
            "我确认",
            "好的，确认下单吧",
            "嗯，确认吧",
            "好的好的确认",
        ],
    )
    async def test_quoted_stage_confirmations(self, message: str) -> None:
        assert staged_transaction_confirmation(message, "quoted") is True

    @pytest.mark.parametrize(
        "message",
        [
            "确认",
            "确认付款",
            "确认支付",
            "确认模拟付款",
            "我要付款",
            "支付吧",
            "嗯嗯付款",
            "好的确认支付",
            "pay",
            "confirm payment",
        ],
    )
    async def test_awaiting_payment_stage_confirmations(self, message: str) -> None:
        assert staged_transaction_confirmation(message, "awaiting_payment") is True

    @pytest.mark.parametrize(
        "message",
        [
            "取消",
            "算了",
            "先不确认",
            "不确认",
            "确认一下",
            "帮我确认一下订单",
            "我要退款",
            "可以便宜点吗",
            "讲个笑话",
            "白色2个",
            "再想想",
            "确认了吗",
            "不买了",
            "确认退款要收费吗",
            "",
            "   ",
        ],
    )
    async def test_ambiguous_or_refusing_turns_never_confirm(self, message: str) -> None:
        assert staged_transaction_confirmation(message, "quoted") is False
        assert staged_transaction_confirmation(message, "awaiting_payment") is False

    @pytest.mark.parametrize(
        ("message", "stage"),
        [
            ("确认付款", "quoted"),  # payment wording waits for the order stage
            ("付款", "quoted"),
            ("下单", "awaiting_payment"),  # the order already exists there
            ("确认结账", "awaiting_payment"),
        ],
    )
    async def test_stage_mismatched_vocabulary_stays_with_the_planner(
        self, message: str, stage: str
    ) -> None:
        assert staged_transaction_confirmation(message, stage) is False

    async def test_unknown_stage_matches_nothing(self) -> None:
        assert staged_transaction_confirmation("确认", "cart") is False
        assert staged_transaction_confirmation("确认下单", "paid") is False


# ── Fixtures ───────────────────────────────────────────────────────────────


class CountingRouter:
    """Router LLM stub that counts calls so tests prove it was NOT consulted."""

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.calls += 1
        del messages, kwargs
        return LLMResponse(
            content='{"route": "shopping", "confidence": 0.99, "reason": "router"}',
            model="test",
        )


class CountingPlanner:
    """Planner LLM stub that counts calls and never touches tools."""

    def __init__(self) -> None:
        self.calls = 0

    async def generate_with_tools(
        self, messages: list[LLMMessage], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        self.calls += 1
        del messages, tools
        return LLMResponse(content="这条消息由规划器处理。", model="test")


@pytest.fixture
async def shop():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with maker() as db:
        db.add(User(id=OWNER, email="confirm@unit.invalid", hashed_password="!"))
        await db.commit()
    service = PurchaseService(maker, MockCommercePort(maker))
    try:
        yield service, maker
    finally:
        await engine.dispose()


async def _quoted(service: PurchaseService) -> None:
    """Drive the visitor's purchase to the quoted stage."""
    view = await service.start(OWNER)
    view = await service.update_cart_lines(
        OWNER,
        view.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=2)],
        view.version,
    )
    await service.prepare_checkout(OWNER, view.purchase_id, view.version)


async def _session_key(maker: async_sessionmaker, session_id: int) -> str:
    async with maker() as db:
        session = ChatSession(
            id=session_id, user_id=OWNER, session_metadata={"access_mode": "private"}
        )
        db.add(session)
        await db.commit()
        return session.session_key


def _conversation(
    service: PurchaseService, maker: async_sessionmaker, provider: Any
) -> CommerceConversation:
    return CommerceConversation(
        service,
        SessionCoordinator(maker),
        ChatMessagePersister(maker),
        provider=provider,
    )


# ── route(): the router LLM is skipped on a staged confirmation ───────────


class TestRouteShortCircuit:
    @pytest.mark.asyncio
    async def test_a_staged_confirmation_never_reaches_the_router(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        router = CountingRouter()
        talk = _conversation(service, maker, router)
        decision = await talk.route(OWNER, "确认")
        assert decision.route == "shopping"
        assert decision.reason == "staged transaction confirmation"
        assert decision.confidence == 1.0
        assert router.calls == 0

    @pytest.mark.asyncio
    async def test_payment_stage_words_short_circuit_too(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        quoted = await service.active(OWNER)
        assert quoted is not None
        await service.commit_checkout(OWNER, quoted.purchase_id, quoted.version)
        router = CountingRouter()
        talk = _conversation(service, maker, router)
        decision = await talk.route(OWNER, "确认付款")
        assert decision.route == "shopping"
        assert decision.reason == "staged transaction confirmation"
        assert router.calls == 0

    @pytest.mark.asyncio
    async def test_non_confirmations_still_consult_the_router(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        router = CountingRouter()
        talk = _conversation(service, maker, router)
        assert (await talk.route(OWNER, "取消")).route == "shopping"
        assert router.calls == 1
        assert (await talk.route(OWNER, "你好")).route == "shopping"
        assert router.calls == 2

    @pytest.mark.asyncio
    async def test_support_task_still_outranks_the_staged_confirmation(self, shop) -> None:
        """A pending support task answers "确认" first: the refund's staged
        confirmation outranks the shopping one, exactly as before."""
        service, maker = shop
        await _quoted(service)
        router = CountingRouter()
        talk = _conversation(service, maker, router)

        async def pending() -> bool:
            return True

        decision = await talk.route(OWNER, "确认", support_task_pending=pending)
        assert decision.route == "support"
        assert decision.reason == "support task in progress"
        assert router.calls == 0


# ── respond(): the planner LLM is skipped on a staged confirmation ────────


class TestRespondInterception:
    @pytest.mark.asyncio
    async def test_bare_confirmation_creates_the_order_without_the_planner(self, shop) -> None:
        """The live defect: "确认" after a quote wobbled between a status
        read ("结果未确认") and the cart. Server-side it is one service call
        and the facts projection; the planner is never consulted."""
        service, maker = shop
        await _quoted(service)
        key = await _session_key(maker, 1)
        planner = CountingPlanner()
        talk = _conversation(service, maker, planner)

        reply = await talk.respond(OWNER, 1, key, "确认")

        assert planner.calls == 0
        assert "尚未付款" in reply.content  # the stage's own next-step guidance
        assert reply.ui is not None and reply.ui.stage == "awaiting_payment"
        active = await service.active(OWNER)
        assert active is not None and active.stage == "awaiting_payment"

    @pytest.mark.asyncio
    async def test_payment_confirmation_settles_without_the_planner(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        quoted = await service.active(OWNER)
        assert quoted is not None
        await service.commit_checkout(OWNER, quoted.purchase_id, quoted.version)
        key = await _session_key(maker, 2)
        planner = CountingPlanner()
        talk = _conversation(service, maker, planner)

        reply = await talk.respond(OWNER, 2, key, "确认付款")

        assert planner.calls == 0
        assert "模拟付款已确认" in reply.content
        assert reply.ui is not None and reply.ui.stage == "paid"

    @pytest.mark.asyncio
    async def test_the_intercepted_turn_persists_server_side_metadata(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        key = await _session_key(maker, 4)
        talk = _conversation(service, maker, CountingPlanner())
        await talk.respond(OWNER, 4, key, "确认下单")
        async with maker() as db:
            row = (
                await db.scalars(
                    select(Message)
                    .where(Message.session_id == 4, Message.role == MessageRole.ASSISTANT)
                    .order_by(Message.id.desc())
                    .limit(1)
                )
            ).one()
        metadata = row.message_metadata
        assert metadata["planner_mode"] == "server_confirmation"
        assert metadata["executed_tools"] == [
            {"tool": "commerce_commit_checkout", "ok": True, "server_side": True}
        ]

    @pytest.mark.asyncio
    async def test_service_refusal_falls_back_to_the_planner(self, shop) -> None:
        """An expired quote or a changed cart is not silently swallowed: the
        turn takes the planner path, which surfaces the provider's state."""
        service, maker = shop
        await _quoted(service)
        key = await _session_key(maker, 5)
        planner = CountingPlanner()
        talk = _conversation(service, maker, planner)

        async def refusing(*args: Any, **kwargs: Any) -> Any:
            raise ConflictError("结算内容已变化，请重新确认")

        service.commit_checkout = refusing  # type: ignore[method-assign]
        reply = await talk.respond(OWNER, 5, key, "确认")

        assert planner.calls == 1
        assert reply.content == "这条消息由规划器处理。"
        active = await service.active(OWNER)
        assert active is not None and active.stage == "quoted"  # nothing advanced
