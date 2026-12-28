"""Server-side transaction tail for the shopping lane.

Contract (red until the product changes):

- At ``quoted`` / ``awaiting_payment`` an explicit confirmation matching
  the last displayed card executes the staged step server-side:
  the router LLM is skipped in ``route()`` and the
  planner LLM is skipped in ``respond()``. The reply is the provider facts
  projection with its next-step guidance, never model prose.
- At ``cart`` a checkout act ("结算", "下单", "checkout" under the same
  padding) quotes the cart server-side the same way. The quote is still
  computed by the provider through ``prepare_checkout``; only the decision
  to call it moves off the planner, which live testing showed skipping the
  call and writing a quote of its own.
- A question mark is never a transaction act ("确认？", "结算?").
- A refused order/payment returns the provider's state without allowing a
  planner to retry, switch targets or skip a confirmation.
- Everything else — questions, negations, cancels, status queries, longer
  sentences, stage-mismatched vocabulary — is NOT a transaction act here:
  routing and the planner decide exactly as before. The tables replace LLM
  guesswork on the unambiguous headwords; they never widen the gate.
- Model prose cannot carry the machine data channels: paired and trailing
  unclosed blocks come off before the reply is persisted, by the frontend's
  own rule, so the record never holds a fabricated block as provider data.

Live background (2026-11-30): a bare "确认" after a quote sometimes read as
a status query ("结果未确认") or dropped the visitor back to the cart, and a
"结算" once returned a fabricated quote inside a fake ``<catalog_data>``
block with no tool call at all — the frontend stripped the block (blank
reply), and the next turn read the block back as current state. All three
tools are zero-arg; the planner chose them from their descriptions alone.
"""

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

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
    staged_transaction_step,
    without_data_channels,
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
            "好的",
            "是的",
            "没错",
            "没问题",
            "可以",
            "ok",
            "OK, thanks",
            "好的，谢谢",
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
            "确认？",
            "确认?",
            "好的？",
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


async def _session_key(maker: async_sessionmaker[AsyncSession], session_id: int) -> str:
    async with maker() as db:
        session = ChatSession(
            id=session_id, user_id=OWNER, session_metadata={"access_mode": "private"}
        )
        db.add(session)
        await db.commit()
        return session.session_key


def _conversation(
    service: PurchaseService, maker: async_sessionmaker[AsyncSession], provider: Any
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
    @pytest.mark.parametrize("stage", ["quoted", "awaiting_payment"])
    @pytest.mark.parametrize("expired", [False, True])
    @pytest.mark.asyncio
    async def test_status_recovery_returns_only_current_actionable_approval(
        self, shop, stage: str, expired: bool
    ) -> None:
        service, maker = shop
        await _quoted(service)
        current = await service.active(OWNER)
        assert current is not None
        if stage == "awaiting_payment":
            current = await service.commit_checkout(OWNER, current.purchase_id, current.version)
        assert current.approval is not None
        if expired:
            future = datetime.now(UTC) + timedelta(days=1)
            service.clock = lambda: future
            service.port.clock = lambda: future
        key = await _session_key(maker, 90)
        talk = _conversation(service, maker, CountingPlanner())
        reply = await talk.respond(OWNER, 90, key, "请查看我当前的购买和订单状态。")
        assert reply.ui is not None
        if expired:
            assert reply.ui.approval is None
        else:
            assert reply.ui.approval is not None
            assert reply.ui.approval.purchase_id == current.purchase_id
            assert reply.ui.approval.action == (
                "confirm_order" if stage == "quoted" else "confirm_payment"
            )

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

        await talk.respond(OWNER, 1, key, "重新结算")
        reply = await talk.respond(OWNER, 1, key, "确认")

        assert planner.calls == 0
        assert "尚未付款" in reply.content  # the stage's own next-step guidance
        assert "订单：" in reply.content and "<catalog_data>" not in reply.content
        assert without_data_channels(reply.content) == reply.content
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

        review = await talk.respond(OWNER, 2, key, "确认付款")
        assert review.ui is not None and review.ui.stage == "awaiting_payment"
        assert "重新核对" in review.content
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
        await talk.respond(OWNER, 4, key, "重新结算")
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
        assert metadata["planner_mode"] == "server_step"
        assert metadata["agent_outcome"] == "server_step"
        assert metadata["executed_tools"] == [
            {"tool": "commerce_commit_checkout", "ok": True, "server_side": True}
        ]

    @pytest.mark.asyncio
    async def test_service_refusal_shows_live_state_without_an_agent_retry(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        key = await _session_key(maker, 5)
        planner = CountingPlanner()
        talk = _conversation(service, maker, planner)

        async def refusing(*args: Any, **kwargs: Any) -> Any:
            raise ConflictError("结算内容已变化，请重新确认")

        service.commit_checkout = refusing
        await talk.respond(OWNER, 5, key, "重新结算")
        reply = await talk.respond(OWNER, 5, key, "确认")

        assert planner.calls == 0
        assert "本次操作未能确认" in reply.content
        assert reply.ui and reply.ui.approval
        active = await service.active(OWNER)
        assert active is not None and active.stage == "quoted"  # nothing advanced


# ── Checkout: the quote step is server-side too ───────────────────────────


class TestCheckoutDetector:
    """Which turns ask for the quote of the cart at ``cart``."""

    @pytest.mark.parametrize(
        "message",
        [
            "结算",
            "去结算",
            "结算吧",
            "结算一下",
            "帮我结算",
            "我要结算",
            "我想结算一下",
            "就结算",
            "结账",
            "下单",
            "我要下单",
            "马上下单",
            "好的，下单吧",
            "提交订单",
            "确认下单",  # no quote exists yet: an ordering act can only make one
            "确认订单",
            "checkout",
            "check out",
            "place order",
            "confirm order",
        ],
    )
    async def test_checkout_acts_at_cart(self, message: str) -> None:
        assert staged_transaction_step(message, "cart") == "checkout"

    @pytest.mark.parametrize(
        "message",
        [
            "好的",  # an acknowledgement answers no known question here
            "是的",
            "确认",
            "取消",
            "再想想",
            "能便宜点吗",
            "不结算",
            "先不结算",
            "不要下单",
            "结算后能退款吗",
            "结算价是多少",
            "结算?",
            "结算？",
            "我想买耳机",
            "白色2个",
            "",
            "  ",
        ],
    )
    async def test_everything_else_at_cart_stays_with_the_planner(self, message: str) -> None:
        assert staged_transaction_step(message, "cart") is None

    async def test_checkout_words_at_other_stages_are_no_step(self) -> None:
        assert staged_transaction_step("结算", "awaiting_payment") is None
        assert staged_transaction_step("下单", "awaiting_payment") is None
        assert staged_transaction_step("结算", "paid") is None
        assert staged_transaction_step("结算", "shopping") is None

    @pytest.mark.parametrize(
        "message", ["重新结算", "重新报价", "再结算一次", "帮我重新结算", "请重新结算"]
    )
    async def test_the_requote_word_is_a_checkout_at_quoted(self, message: str) -> None:
        """After an expired quote the only move is a new quote; re-quoting
        advances nothing, the visitor still confirms the fresh one."""
        assert staged_transaction_step(message, "quoted") == "checkout"

    @pytest.mark.parametrize("message", ["结算", "结算吧", "结算?", "重新结算？"])
    async def test_a_bare_checkout_at_quoted_is_no_step(self, message: str) -> None:
        """A quote is already on display: a bare "结算" may mean "make it
        new" or "yes", and that reading is the planner's. A question is never
        a step, re-quote wording included."""
        assert staged_transaction_step(message, "quoted") is None

    async def test_reconfirm_is_not_a_confirmation(self) -> None:
        """\"重新确认\" follows an expired quote: the visitor believes they
        are confirming, but there is nothing fresh to confirm yet. Left to
        the planner, which re-quotes and asks again."""
        assert staged_transaction_step("重新确认", "quoted") is None
        assert staged_transaction_step("重新确认", "awaiting_payment") is None


async def _cart(service: PurchaseService) -> None:
    """Drive the visitor's purchase to the cart stage."""
    view = await service.start(OWNER)
    await service.update_cart_lines(
        OWNER,
        view.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=2)],
        view.version,
    )


class TestCheckoutStep:
    @pytest.mark.asyncio
    async def test_route_skips_the_router_on_a_checkout_act(self, shop) -> None:
        service, maker = shop
        await _cart(service)
        router = CountingRouter()
        talk = _conversation(service, maker, router)
        decision = await talk.route(OWNER, "结算")
        assert decision.route == "shopping"
        assert decision.reason == "staged transaction checkout"
        assert decision.confidence == 1.0
        assert router.calls == 0

    @pytest.mark.asyncio
    async def test_route_still_consults_the_router_for_other_cart_turns(self, shop) -> None:
        service, maker = shop
        await _cart(service)
        router = CountingRouter()
        talk = _conversation(service, maker, router)
        assert (await talk.route(OWNER, "再想想")).route == "shopping"
        assert router.calls == 1
        assert (await talk.route(OWNER, "好的")).route == "shopping"
        assert router.calls == 2

    @pytest.mark.asyncio
    async def test_checkout_quotes_the_cart_without_the_planner(self, shop) -> None:
        """The live defect: a "结算" answered with no tool call, the planner
        writing a quote of its own. Server-side the provider computes the
        quote and the facts projection carries it; the planner never runs."""
        service, maker = shop
        await _cart(service)
        key = await _session_key(maker, 11)
        planner = CountingPlanner()
        talk = _conversation(service, maker, planner)

        reply = await talk.respond(OWNER, 11, key, "结算")

        assert planner.calls == 0
        assert reply.ui is not None and reply.ui.stage == "quoted"
        assert "请核对报价" in reply.content  # describe(): the stage's own guidance
        assert "报价：" in reply.content and "总价" in reply.content
        active = await service.active(OWNER)
        assert active is not None and active.stage == "quoted"

    @pytest.mark.asyncio
    async def test_checkout_hands_over_the_live_version(self, shop) -> None:
        """The planner once quoted with a version copied from older history
        and was refused ("购买内容已变化"). The server step reads the version
        off the live view, so the first call is the right one."""
        service, maker = shop
        await _cart(service)
        live = await service.active(OWNER)
        assert live is not None and live.version >= 2
        key = await _session_key(maker, 12)
        seen: list[int] = []
        real = service.prepare_checkout

        async def recording(owner: int, purchase_id: str, version: int) -> Any:
            seen.append(version)
            return await real(owner, purchase_id, version)

        service.prepare_checkout = recording
        talk = _conversation(service, maker, CountingPlanner())
        reply = await talk.respond(OWNER, 12, key, "结算")
        assert seen == [live.version]
        assert reply.ui is not None and reply.ui.stage == "quoted"

    @pytest.mark.asyncio
    async def test_an_ordering_act_at_cart_only_makes_the_quote(self, shop) -> None:
        """No quote has been shown, so "确认下单" cannot confirm one: it
        produces the quote, and the order still waits for the next yes."""
        service, maker = shop
        await _cart(service)
        key = await _session_key(maker, 13)
        talk = _conversation(service, maker, CountingPlanner())
        reply = await talk.respond(OWNER, 13, key, "确认下单")
        assert reply.ui is not None and reply.ui.stage == "quoted"
        active = await service.active(OWNER)
        assert active is not None and active.stage == "quoted"
        assert all(block.type != "payment" for block in active.blocks)  # no order yet

    @pytest.mark.asyncio
    async def test_service_refusal_falls_back_to_the_planner(self, shop) -> None:
        service, maker = shop
        await _cart(service)
        key = await _session_key(maker, 14)
        planner = CountingPlanner()
        talk = _conversation(service, maker, planner)

        async def refusing(*args: Any, **kwargs: Any) -> Any:
            raise ConflictError("请先选择商品和数量")

        service.prepare_checkout = refusing
        reply = await talk.respond(OWNER, 14, key, "结算")

        assert planner.calls == 1
        assert reply.content == "这条消息由规划器处理。"
        active = await service.active(OWNER)
        assert active is not None and active.stage == "cart"  # nothing advanced

    @pytest.mark.asyncio
    async def test_other_cart_turns_still_reach_the_planner(self, shop) -> None:
        service, maker = shop
        await _cart(service)
        key = await _session_key(maker, 15)
        planner = CountingPlanner()
        talk = _conversation(service, maker, planner)
        await talk.respond(OWNER, 15, key, "再想想")
        await talk.respond(OWNER, 15, key, "结算后能退款吗")
        assert planner.calls == 2


# ── Model prose cannot carry the machine data channels ─────────────────────


class TestWithoutDataChannels:
    @pytest.mark.parametrize(
        ("prose", "expected"),
        [
            ("前文\n<catalog_data>\n假报价\n</catalog_data>\n后文", "前文\n后文"),
            ("<catalog_data>只有块</catalog_data>", ""),
            ("说明文字\n<catalog_data>\n{}\n</catalog_data>", "说明文字"),
            ("流式未闭合<session_memory>x", "流式未闭合"),
            ("a\n\n\n\nb", "a\n\nb"),
            ("<graph_data>1</graph_data><recent_orders>2</recent_orders>尾部", "尾部"),
            ("纯文案，没有通道", "纯文案，没有通道"),
            ("  边饰  ", "边饰"),
            ("引用 <catalog_data> 这个词的句子", "引用"),
            ("", ""),
        ],
    )
    async def test_paired_and_unclosed_blocks_come_off(self, prose: str, expected: str) -> None:
        assert without_data_channels(prose) == expected


class ScriptedProsePlanner:
    """Planner stub: tool-call steps then a final prose turn."""

    def __init__(self, script: list[tuple[str, dict[str, Any]] | str]) -> None:
        self.script = list(script)
        self.calls = 0

    async def generate_with_tools(
        self, messages: list[LLMMessage], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        self.calls += 1
        del messages, tools
        step = self.script.pop(0)
        if isinstance(step, str):
            return LLMResponse(content=step, model="test")
        tool, arguments = step
        return LLMResponse(
            content="",
            model="test",
            tool_calls=[
                {"id": "call-1", "name": "commerce_" + tool, "arguments": json.dumps(arguments)}
            ],
        )


FABRICATED_QUOTE = (
    "<catalog_data>\n模拟报价已生成，尚未下单/付款。\n"
    "报价单：购物车小计 ¥671.00，有效期至 2026-11-29T18:04:47Z。\n</catalog_data>"
)


class TestModelProseChannels:
    @pytest.mark.asyncio
    async def test_a_fabricated_channel_leaves_no_trace_on_record(self, shop) -> None:
        """The live pollution: the planner's invented quote block was
        persisted, and the NEXT turn read it back as current state. Off the
        record, the turn falls to the server's own fallback sentence."""
        service, maker = shop
        await _cart(service)
        key = await _session_key(maker, 21)
        planner = ScriptedProsePlanner([FABRICATED_QUOTE])
        talk = _conversation(service, maker, planner)

        reply = await talk.respond(OWNER, 21, key, "再想想")

        assert planner.calls == 1
        assert "<catalog_data>" not in reply.content
        assert "模拟报价已生成" not in reply.content
        assert reply.content == "本演示读取独立虚拟商城API，请说明商品、偏好和数量。"
        async with maker() as db:
            row = (
                await db.scalars(
                    select(Message)
                    .where(Message.session_id == 21, Message.role == MessageRole.ASSISTANT)
                    .order_by(Message.id.desc())
                    .limit(1)
                )
            ).one()
        assert "<catalog_data>" not in row.content

    @pytest.mark.asyncio
    async def test_a_channel_inside_advice_goes_but_provider_facts_stay(self, shop) -> None:
        """Only MODEL prose is cleaned: the provider projection published
        after the advice is the real channel and must survive untouched."""
        service, maker = shop
        key = await _session_key(maker, 22)
        planner = ScriptedProsePlanner(
            [
                ("search_products", {"query": "耳机"}),
                "这款很合适。\n<catalog_data>模型编的库存 999</catalog_data>\n需要几个颜色？",
            ]
        )
        talk = _conversation(service, maker, planner)

        reply = await talk.respond(OWNER, 22, key, "看看耳机")

        assert reply.content.startswith("推荐建议")
        assert "这款很合适。" in reply.content and "需要几个颜色？" in reply.content
        assert "模型编的库存" not in reply.content
        assert "<catalog_data>" not in reply.content
        assert "购物事实来自独立内部虚拟商城API" in reply.content
        history = await talk._bounded_history(22)
        assert history[-1].content.startswith("<catalog_data>")
        assert "购物事实来自独立内部虚拟商城API" in history[-1].content
        assert history[-1].content.endswith("</catalog_data>")


# ── The tool-layer gate: the planner cannot advance the tail on its own ───


class ToolLayerGatePlanner:
    """Planner stub: one scripted tool call, then a prose turn."""

    def __init__(self, tool: str, arguments: dict[str, Any] | None = None) -> None:
        self.tool, self.arguments, self.calls = tool, dict(arguments or {}), 0
        self.tool_results: list[str] = []
        if tool == "refund_order":
            self.arguments.setdefault("refund_scope", "full")

    async def generate_with_tools(
        self, messages: list[LLMMessage], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        self.calls += 1
        self.tool_results = [m.content for m in messages if m.role == "tool"]
        if self.calls > 1:
            return LLMResponse(content="好的。", model="test")
        return LLMResponse(
            content="",
            model="test",
            tool_calls=[
                {
                    "id": "gate-1",
                    "name": "commerce_" + self.tool,
                    "arguments": json.dumps(self.arguments),
                }
            ],
        )


class TestToolLayerGate:
    """Live: "结算?" reached the planner (the server step rightly stood
    down — a question is no act) and the planner quoted anyway. The tool
    itself now asks the same question the server step asked."""

    @pytest.mark.asyncio
    async def test_a_question_cannot_be_quoted_by_the_planner(self, shop) -> None:
        service, maker = shop
        await _cart(service)
        key = await _session_key(maker, 31)
        planner = ToolLayerGatePlanner("prepare_checkout", {"expected_version": 2})
        talk = _conversation(service, maker, planner)

        reply = await talk.respond(OWNER, 31, key, "结算?")

        assert planner.calls == 2  # the tool refused, the planner answered in prose
        assert any("does not ask for this step" in r for r in planner.tool_results)
        active = await service.active(OWNER)
        assert active is not None and active.stage == "cart"  # nothing advanced
        assert "请核对报价" not in reply.content

    @pytest.mark.asyncio
    async def test_a_vague_turn_cannot_order_by_the_planner(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        key = await _session_key(maker, 32)
        planner = ToolLayerGatePlanner("commit_checkout")
        talk = _conversation(service, maker, planner)

        await talk.respond(OWNER, 32, key, "再想想")

        assert any("does not ask for this step" in r for r in planner.tool_results)
        active = await service.active(OWNER)
        assert active is not None and active.stage == "quoted"

    @pytest.mark.asyncio
    async def test_a_vague_turn_cannot_pay_by_the_planner(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        quoted = await service.active(OWNER)
        assert quoted is not None
        await service.commit_checkout(OWNER, quoted.purchase_id, quoted.version)
        key = await _session_key(maker, 33)
        planner = ToolLayerGatePlanner("mock_pay")
        talk = _conversation(service, maker, planner)

        await talk.respond(OWNER, 33, key, "能便宜点吗")

        assert any("does not ask for this step" in r for r in planner.tool_results)
        active = await service.active(OWNER)
        assert active is not None and active.stage == "awaiting_payment"

    @pytest.mark.asyncio
    async def test_a_rejected_order_cannot_enable_a_planner_retry(self, shop) -> None:
        service, maker = shop
        await _quoted(service)
        quoted = await service.active(OWNER)
        assert quoted is not None
        calls = 0

        async def refusing(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise ConflictError("报价已过期，请重新试算并确认")

        service.commit_checkout = refusing
        key = await _session_key(maker, 34)
        planner = ToolLayerGatePlanner("commit_checkout")
        talk = _conversation(service, maker, planner)

        await talk.respond(OWNER, 34, key, "重新结算")
        result = await talk.respond(OWNER, 34, key, "确认下单")
        assert calls == 1
        assert not planner.tool_results
        assert result.ui and result.ui.stage == "quoted"

    @pytest.mark.asyncio
    async def test_an_expired_quote_is_requoted_server_side(self, shop) -> None:
        """\"重新结算\" after an expired quote is a checkout act at "quoted":
        the server re-quotes with the live version and the planner never
        runs. The visitor confirms the fresh quote next."""
        service, maker = shop
        await _quoted(service)
        key = await _session_key(maker, 35)
        planner = ToolLayerGatePlanner("prepare_checkout")
        talk = _conversation(service, maker, planner)

        reply = await talk.respond(OWNER, 35, key, "重新结算")

        assert planner.calls == 0
        assert reply.ui is not None and reply.ui.stage == "quoted"
        assert "请核对报价" in reply.content

    @pytest.mark.asyncio
    async def test_tools_without_a_message_keep_their_old_behaviour(self, shop) -> None:
        """Direct callers of create_commerce_tools pass no message: the tail
        tools answer to the caller, exactly as before the gate existed."""
        from app.services.commerce.tools import create_commerce_tools

        service, _maker = shop
        await _quoted(service)
        current = await service.active(OWNER)
        registry = create_commerce_tools(service, OWNER, [], current)
        result = await registry.execute(
            "commerce:commit_checkout", {}, user_id=OWNER, session_id=None, language=None
        )
        assert result.success is True
        active = await service.active(OWNER)
        assert active is not None and active.stage == "awaiting_payment"


@pytest.mark.parametrize(
    "message",
    [
        "不要加入购物车并结算",
        "加入购物车并结算？",
        "怎么加入购物车并结算",
        "加入购物车并结算，取消报价",
        "如果加入购物车并结算，会多少钱？",
        "加入购物车，先不结算",
        "add this to cart and check out later",
    ],
)
def test_combined_quote_requires_explicit_checkout(message):
    from app.services.commerce.conversation import quote_after_cart_edit

    assert not quote_after_cart_edit(message)


async def test_checkout_after_cart_mutation_is_turn_and_version_bound(shop):
    from app.services.commerce.tools import create_commerce_tools

    service, _ = shop
    start = await service.start(OWNER)
    message = "请把 ANC-02 一件加入购物车并结算，等我确认再下单。"
    views = []
    registry = create_commerce_tools(service, OWNER, views, start, user_message=message)
    added = await registry.execute(
        "commerce:update_cart_lines",
        {"lines": [{"sku_id": "ANC-02", "quantity": 1}], "expected_version": start.version},
        user_id=OWNER,
    )
    assert added.success, added.message
    cart = views[-1]
    from app.services.commerce.tools import planner_snapshot

    snapshot = planner_snapshot(cart)
    assert snapshot["version"] == cart.version
    assert all("cart_version" not in b["cart"] for b in snapshot["blocks"] if b["type"] == "cart")
    other = create_commerce_tools(service, OWNER, [], cart, user_message=message)

    async def prepare(tools, version):
        return await tools.execute(
            "commerce:prepare_checkout", {"expected_version": version}, user_id=OWNER
        )

    assert not (await prepare(other, cart.version)).success
    assert not (await prepare(registry, start.version)).success
    assert (await prepare(registry, cart.version)).success
    assert views[-1].stage == "quoted" and views[-1].approval.action == "confirm_order"
    assert staged_transaction_step(message, "quoted") is None
    assert staged_transaction_step(message, "awaiting_payment") is None
    assert (
        staged_transaction_step("请按刚才两家店各一台的购物车生成结算报价，先不要下单。", "cart")
        == "checkout"
    )
