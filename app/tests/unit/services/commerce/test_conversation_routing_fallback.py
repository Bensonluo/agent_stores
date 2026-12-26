"""Semantic routing degrades to bounded rule routing, selection-only.

Contract (red until the product changes):
- The shopping/support LLM router failing (exception, garbage output, invalid
  route, invalid confidence) no longer fails the whole turn: a bounded keyword
  rule router takes over SELECTION only.
- Ambiguous rule input defaults to the support lane — missing a shopping turn
  is recoverable, steering a visitor into the transaction lane is not.
- Degraded routing never touches purchase state and never bypasses the
  confirmation gates: those live in PurchaseService/tools, untouched here.
- A healthy LLM router verdict still wins over the rules.
"""

from typing import Any
from unittest.mock import Mock

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.models.database.base import Base
from app.models.database.user import User
from app.services.commerce.conversation import CommerceConversation
from app.services.commerce.mock_port import MockCommercePort
from app.services.commerce.service import PurchaseService
from app.services.llm.base import LLMMessage, LLMResponse


class RouterStub:
    """Configurable router LLM: raise, emit garbage, or answer strict JSON."""

    def __init__(self, *, content: str | None = None, error: Exception | None = None) -> None:
        self.content = content
        self.error = error

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        del messages, kwargs
        if self.error is not None:
            raise self.error
        return LLMResponse(content=self.content or "", model="test")


@pytest.fixture
async def purchases():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with maker() as db:
        db.add(User(id=1, email="routing@unit.invalid", hashed_password="!"))
        await db.commit()
    service = PurchaseService(maker, MockCommercePort(maker))
    try:
        yield service
    finally:
        await engine.dispose()


def conversation(provider: RouterStub) -> CommerceConversation:
    return CommerceConversation(
        purchases=None,  # type: ignore[arg-type] # replaced per-test below
        coordinator=Mock(),
        persister=Mock(),
        provider=provider,
    )


async def _route(provider: RouterStub, purchases, message: str):
    talk = CommerceConversation(
        purchases=purchases, coordinator=Mock(), persister=Mock(), provider=provider
    )
    return await talk.route(1, message)


@pytest.mark.asyncio
async def test_router_exception_degrades_to_rule_routing_shopping(purchases):
    decision = await _route(
        RouterStub(error=RuntimeError("router LLM exploded")), purchases, "我想买降噪耳机"
    )
    assert decision.route == "shopping"
    assert decision.fallback is True
    assert 0.0 <= decision.confidence <= 1.0
    assert "fallback" in decision.reason
    # Selection only: no purchase state was created by routing.
    assert await purchases.active(1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        "",
        "not json at all",
        '{"route":"hacking","confidence":0.9}',
        '{"route":"shopping"}',
        '{"route":"shopping","confidence":"high"}',
        '{"route":"shopping","confidence":true}',
        '{"route":"shopping","confidence":7.5}',
        '{"route":123,"confidence":0.5}',
    ],
)
async def test_invalid_router_output_degrades_instead_of_failing(purchases, content):
    decision = await _route(RouterStub(content=content), purchases, "帮我推荐一款键盘")
    assert decision.route == "shopping"
    assert decision.fallback is True


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["我要退货", "怎么转人工客服", "where is my refund?"])
async def test_support_language_stays_support_under_fallback(purchases, message):
    decision = await _route(RouterStub(error=RuntimeError("down")), purchases, message)
    assert decision.route == "support"
    assert decision.fallback is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "请帮我盯着这款台灯，降到 90 元就提醒我",  # synthetic scenario: price watch alone
        "这个显示器什么时候降价",
        "Watch the price on the tent and tell me when it drops",
    ],
)
async def test_price_watch_language_reaches_shopping_under_fallback(purchases, message):
    # A price watch names no buy/order word. Under keyword fallback it went
    # to support, where nothing can set a watch, and the request was dropped.
    decision = await _route(RouterStub(error=RuntimeError("down")), purchases, message)
    assert decision.route == "shopping"
    assert decision.fallback is True


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["降价了能退差价吗", "盯着退款进度"])
async def test_watch_words_do_not_pull_support_language_into_shopping(purchases, message):
    decision = await _route(RouterStub(error=RuntimeError("down")), purchases, message)
    assert decision.route == "support"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "你好",
        "今天天气怎么样",
        "买的东西坏了要退",  # 1 shopping term vs 1 support term: tie -> support
    ],
)
async def test_ambiguous_or_keywordless_language_defaults_to_support(purchases, message):
    decision = await _route(RouterStub(error=RuntimeError("down")), purchases, message)
    assert decision.route == "support"
    assert decision.fallback is True


@pytest.mark.asyncio
async def test_healthy_llm_verdict_wins_over_rules(purchases):
    # No shopping keyword at all: only the semantic LLM reading routes this
    # to shopping. The fallback must not shadow a healthy router.
    decision = await _route(
        RouterStub(content='{"route":"shopping","confidence":0.91,"reason":"gifting"}'),
        purchases,
        "帮朋友的新家凑一套开场装备",
    )
    assert decision.route == "shopping"
    assert decision.fallback is False
    assert decision.reason == "gifting"


@pytest.mark.asyncio
async def test_price_watch_only_verdict_does_not_swallow_mixed_supported_request(purchases):
    decision = await _route(
        RouterStub(
            content='{"route":"mixed","confidence":0.91,"reason":"compare and policy",'
            '"policy_question":"Can I return it?","price_watch_only":true}'
        ),
        purchases,
        "帮我挑耳机，降价通知我，能退吗？",
    )
    assert decision.route == "mixed"
    assert decision.policy_question == "Can I return it?"
    assert decision.price_watch_only is False


@pytest.mark.asyncio
async def test_capability_overview_does_not_swallow_mixed_supported_request(purchases):
    decision = await _route(
        RouterStub(
            content='{"route":"mixed","confidence":0.91,"reason":"compare and policy",'
            '"policy_question":"Can I return it?","capability_overview_only":true}'
        ),
        purchases,
        "你能做什么？帮我挑耳机，能退吗？",
    )
    assert decision.route == "mixed"
    assert decision.policy_question == "Can I return it?"
    assert decision.capability_overview_only is False


@pytest.mark.asyncio
async def test_fallback_event_is_logged(purchases, caplog):
    provider = RouterStub(error=RuntimeError("router LLM exploded"))
    with caplog.at_level("WARNING", logger="app.services.commerce.conversation"):
        decision = await _route(provider, purchases, "来一副耳机")
    assert decision.route == "shopping"
    assert any("rule routing" in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# Support-task precedence: an in-progress support task outranks the router
# ---------------------------------------------------------------------------


class _CountingRouter(RouterStub):
    """Router stub that counts calls so a test can prove it was NOT consulted."""

    def __init__(self) -> None:
        super().__init__(content='{"route": "shopping", "confidence": 0.99, "reason": "x"}')
        self.calls = 0

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.calls += 1
        return await super().generate(messages, **kwargs)


@pytest.mark.asyncio
async def test_support_task_in_progress_skips_the_router(purchases) -> None:
    """Mid-refund, 'ORD1001' is a slot answer, not a shopping query. With a
    support task pending the turn goes to support without the router LLM
    being consulted at all — the hijack observed live cannot recur."""
    router = _CountingRouter()
    talk = CommerceConversation(
        purchases=purchases, coordinator=Mock(), persister=Mock(), provider=router
    )

    async def pending() -> bool:
        return True

    decision = await talk.route(1, "ORD1001", support_task_pending=pending)
    assert decision.route == "support"
    assert decision.confidence == 1.0
    assert decision.reason == "support task in progress"
    assert router.calls == 0  # the router never saw the message


@pytest.mark.asyncio
async def test_no_support_task_keeps_router_verdict(purchases) -> None:
    router = _CountingRouter()
    talk = CommerceConversation(
        purchases=purchases, coordinator=Mock(), persister=Mock(), provider=router
    )

    async def not_pending() -> bool:
        return False

    decision = await talk.route(1, "我想买耳机", support_task_pending=not_pending)
    assert decision.route == "shopping"
    assert router.calls == 1


@pytest.mark.asyncio
async def test_failing_pending_reader_leaves_routing_unchanged(purchases) -> None:
    """Best-effort: a reader that raises must not break routing — the router
    decides exactly as before the precedence existed."""
    router = _CountingRouter()
    talk = CommerceConversation(
        purchases=purchases, coordinator=Mock(), persister=Mock(), provider=router
    )

    async def broken() -> bool:
        raise RuntimeError("checkpoint read failed")

    decision = await talk.route(1, "我想买耳机", support_task_pending=broken)
    assert decision.route == "shopping"
    assert router.calls == 1


@pytest.mark.asyncio
async def test_no_reader_keeps_legacy_routing(purchases) -> None:
    router = _CountingRouter()
    talk = CommerceConversation(
        purchases=purchases, coordinator=Mock(), persister=Mock(), provider=router
    )
    decision = await talk.route(1, "ORD1001")
    assert decision.route == "shopping"  # legacy behaviour preserved for callers without a reader
    assert router.calls == 1


@pytest.mark.parametrize(
    ("message", "lane", "topic"),
    [
        ("帮忙配一套，两件合计九百以内。", "shopping", None),
        ("有 280 以内的其他方案吗？", "shopping", None),
        ("Show me some options below 375 CNY", "shopping", None),
        ("退回时邮费怎么算？", "shopping", "shipping_insurance"),
        ("Where can I request a refund?", "shopping", "returns_policy"),
        ("看订单是否需要登录？", "shopping", "account_password"),
        ("Can I see my orders without an account?", "shopping", "account_password"),
        ("where is my refund?", "support", None),
        ("翻译一下“谁付退货运费”", "support", None),
        ("我喜欢看书，一天看三十页以内合适吗？", "support", None),
        ("300元以内退货运费谁付？", "support", None),
        ("退款跟运费能不能一起问人工客服？", "support", None),
    ],
)
async def test_degraded_selection_respects_request_shape(purchases, message, lane, topic):
    decision = await _route(RouterStub(error=RuntimeError("down")), purchases, message)
    assert (decision.route, decision.policy_topic, decision.fallback) == (lane, topic, True)
    assert await purchases.active(1) is None


async def test_router_and_policy_projection_share_the_same_reviewed_topics(purchases):
    import json

    from app.services.commerce.conversation import ROUTE_PROMPT
    from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS, GUEST_POLICY_TOPICS

    for key in GUEST_POLICY_TOPICS:
        assert key in ROUTE_PROMPT
        assert key in GUEST_FAQ_ANSWERS and key + "_en" in GUEST_FAQ_ANSWERS
        response = json.dumps({"route": "support", "confidence": 0.9, "policy_topic": key})
        decision = await _route(RouterStub(content=response), purchases, "policy information")
        assert decision.policy_topic == key
    assert await purchases.active(1) is None


@pytest.mark.parametrize(
    "message",
    ["其他平台的订单可以申请退款吗", "Please track an order I made with a different seller."],
)
async def test_cross_store_guidance_cannot_target_the_local_order(purchases, message):
    router = _CountingRouter()
    decision = await _route(router, purchases, message)
    assert decision.guidance == "outside_order_scope"
    assert not router.calls and await purchases.active(1) is None


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {"policy_topics": ["returns_policy", "modify_address"]},
            ("returns_policy", "modify_address"),
        ),
        (
            {"policy_topics": ["invoice", "invoice", "account_password"]},
            ("invoice", "account_password"),
        ),
        ({"policy_topics": ["invoice", "missing"]}, ()),
        ({"policy_topics": ["invoice", 1]}, ()),
        ({"policy_topics": ["invoice"] * 4}, ()),
        ({"policy_topics": "invoice"}, ()),
        ({"policy_topics": ["invoice"], "refund_scope": "partial"}, ()),
        ({"policy_topics": ["invoice"], "refund_scope": "full"}, ()),
        ({"policy_topics": ["invoice"], "route": "shopping"}, ()),
        (
            {
                "policy_topics": ["invoice"],
                "route": "mixed",
                "policy_question": "Can I get an invoice?",
            },
            ("invoice",),
        ),
        (
            {
                "policy_topics": ["returns_policy"],
                "route": "mixed",
                "policy_question": "Must support returns",
                "policy_relation": "required",
            },
            (),
        ),
    ],
)
def test_parse_only_bounded_reviewed_policy_topic_lists(fields, expected):
    import json

    response = LLMResponse(
        content=json.dumps({"route": "support", "confidence": 0.9, **fields}), model="test"
    )
    assert CommerceConversation._parse_route_response(response).policy_topics == expected


async def test_semantic_router_composes_multiple_topics(purchases):
    import json

    message = "演示退款后得打包寄回吗？会不会收集我的真实收件地址？"
    decision = await _route(
        RouterStub(
            content=json.dumps(
                {
                    "route": "support",
                    "confidence": 0.99,
                    "policy_topics": ["returns_policy", "modify_address"],
                }
            )
        ),
        purchases,
        message,
    )
    assert decision.route == "shopping"
    assert decision.policy_topics == ("returns_policy", "modify_address")
    assert decision.policy_question is None
    assert await purchases.active(1) is None


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("如果点确认下单，还要再点一次付款么？我是在问流程。", True),
        ("Do I need to confirm the order and payment separately?", True),
        ("确认下单以后还需要再确认付款吗？再推荐一款耳机。", False),
        ("确认下单和付款", False),
        ("翻译一下确认下单后还需要确认付款吗", False),
        ("确认下单后还需要确认付款吗？然后帮我查订单。", False),
    ],
)
def test_confirmation_process_requires_a_complete_information_request(message, expected):
    from app.services.commerce.visitor_routing import confirmation_process_question

    assert confirmation_process_question(message) is expected


def test_malformed_policy_topics_cannot_fall_back_to_a_partial_scalar():
    import json

    response = LLMResponse(
        content=json.dumps(
            {
                "route": "support",
                "confidence": 0.9,
                "policy_topics": ["returns_policy", "unknown-policy"],
                "policy_topic": "returns_policy",
            }
        ),
        model="test",
    )
    decision = CommerceConversation._parse_route_response(response)
    assert decision.policy_topic is None and decision.policy_topics == ()
