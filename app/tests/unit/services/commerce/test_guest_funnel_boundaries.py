"""Guest routing must preserve service requests and staged transaction authority."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from app.api.v1.guest import GuestChatRequest, _plan_turn
from app.config.settings import settings
from app.models.schemas.commerce import CatalogTaxonomy
from app.services.commerce.conversation import CommerceConversation
from app.services.intent.exemplar_store import ExemplarMatch
from app.services.intent.guest_funnel import GuestIntentFunnel
from app.services.llm.base import LLMResponse


@pytest.fixture
def guest(monkeypatch):
    monkeypatch.setattr(settings, "GUEST_INTENT_FUNNEL_ENABLED", True)
    catalog = CatalogTaxonomy.model_validate(
        {
            "categories": [
                {
                    "category_id": "keyboard",
                    "name": "机械键盘",
                    "description": "测试键盘",
                    "attributes": [{"name": "配列", "allowed_values": ["87键", "104键"]}],
                }
            ]
        }
    )
    purchases = Mock()
    purchases.active = AsyncMock(
        return_value=SimpleNamespace(stage="shopping", purchase_id=str(uuid4()), version=3)
    )
    purchases.discover_catalog = AsyncMock(return_value=catalog)
    talk = CommerceConversation(
        purchases,
        coordinator=Mock(),
        persister=Mock(),
        provider=Mock(generate=AsyncMock()),
        # A mistaken high score must never outrank protected actions or support.
        intent_funnel=GuestIntentFunnel(
            recall=Mock(
                match_label=AsyncMock(return_value=ExemplarMatch("catalog_search", 0.99, {}))
            )
        ),
    )
    monkeypatch.setattr(talk, "_bounded_history", AsyncMock(return_value=[]))
    monkeypatch.setattr(talk.refund_confirmations, "load", AsyncMock(return_value=None))
    yield talk
    purchases.commit_checkout.assert_not_called()
    purchases.mock_pay.assert_not_called()
    purchases.update_cart_lines.assert_not_called()


def _request(text, **kwargs):
    return GuestChatRequest(message=text, session_id=7, expected_session_key=str(uuid4()), **kwargs)


def _router(talk, route, **fields):
    talk.provider.generate.return_value = LLMResponse(
        content=json.dumps({"route": route, "confidence": 0.97, **fields}), model="test"
    )


async def test_clear_read_only_catalog_request_uses_early_decision(guest):
    plan = await _plan_turn(
        _request("帮我找机械键盘，预算200元，只看现货。"),
        guest,
        1,
        AsyncMock(return_value=False),
    )
    assert plan.steps == ("shopping",) and not plan.decision.fallback
    assert plan.decision.layer == "rule_based"
    guest.provider.generate.assert_not_awaited()
    guest.purchases.discover_catalog.assert_awaited_once()


async def test_verified_catalog_and_vector_hit_can_skip_semantic_router(guest):
    decision = await guest.route(1, "想挑一把便宜点的机械键盘", session_id=7)
    assert decision.route == "shopping" and decision.layer == "vector_recall"
    guest.provider.generate.assert_not_awaited()


@pytest.mark.parametrize("text", ["你好", "人工客服"])
async def test_support_rules_precede_catalog_recall_in_an_active_shopping_session(guest, text):
    plan = await _plan_turn(_request(text), guest, 1, AsyncMock(return_value=False))
    assert plan.steps == ("support",)
    assert plan.decision.layer == "rule_based"
    guest.intent_funnel.recall.match_label.assert_not_awaited()
    guest.provider.generate.assert_not_awaited()


@pytest.mark.parametrize("text", ["想挑一款便宜点的折叠屏", "我还想看看别的款式"])
async def test_catalog_score_without_category_or_turn_evidence_cannot_shortcut(guest, text):
    _router(guest, "shopping")
    decision = await guest.route(1, text, session_id=7)
    assert decision.route == "shopping" and not decision.fallback
    guest.provider.generate.assert_awaited_once()


async def test_vector_unavailable_keeps_original_semantic_path(guest):
    guest.intent_funnel.recall.match_label.side_effect = TimeoutError
    _router(guest, "shopping")
    decision = await guest.route(1, "想挑一把便宜点的机械键盘", session_id=7)
    assert decision.route == "shopping" and not decision.fallback
    guest.provider.generate.assert_awaited_once()


async def test_unavailable_taxonomy_preserves_semantic_route(guest):
    guest.purchases.discover_catalog.side_effect = TimeoutError
    _router(guest, "shopping")
    decision = await guest.route(1, "帮我找机械键盘，预算200元，只看现货。", session_id=7)
    assert decision.route == "shopping" and not decision.fallback
    guest.provider.generate.assert_awaited_once()


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("退货运费怎么算？", ("shopping", "policy")),
        ("必须支持七天无理由退货。", ("policy_gate", "shopping")),
    ],
)
async def test_price_lookup_cannot_drop_independent_or_required_policy(guest, question, expected):
    _router(guest, "mixed", policy_question=question)
    body = _request("帮我找机械键盘，预算200元。" + question)
    plan = await _plan_turn(body, guest, 1, AsyncMock(return_value=False))
    assert plan.steps == expected
    assert plan.decision.route == "mixed" and plan.decision.policy_question
    assert not plan.decision.fallback
    guest.provider.generate.assert_awaited_once()


@pytest.mark.parametrize(
    "text",
    [
        "请把‘帮我找机械键盘，预算200元’翻译成法语。",
        "Translate 'find a 机械键盘 under 200 yuan' into French.",
        "帮我把机械键盘价格不超过200元这句话改写一下。",
        "之前买的机械键盘价格不超过200元，坏了怎么投诉？",
        "你知道机械键盘价格和股价有什么关系吗？",
    ],
)
async def test_category_and_budget_do_not_override_support_request(guest, text):
    _router(guest, "support")
    plan = await _plan_turn(_request(text), guest, 1, AsyncMock(return_value=False))
    assert plan.steps == ("support",)
    assert not plan.decision.fallback


@pytest.mark.parametrize(
    ("stage", "text"),
    [
        ("shopping", "找有现货的机械键盘，预算200元，帮我付款。"),
        ("shopping", "只要价格低于200就帮我拍下机械键盘。"),
        ("shopping", "机械键盘按上次地址直接寄，预算200元。"),
        ("quoted", "只要价格不超过200元就下单。"),
        ("awaiting_payment", "机械键盘价格是多少，已经付款了吗？"),
        ("paid", "查机械键盘的价格，我只想退其中一个。"),
    ],
)
async def test_payment_and_refund_context_still_use_semantic_route(guest, stage, text):
    guest.purchases.active.return_value.stage = stage
    _router(guest, "shopping", refund_scope="partial" if stage == "paid" else "other")
    decision = await guest.route(1, text, session_id=7)
    assert decision.route == "shopping" and not decision.fallback
    guest.provider.generate.assert_awaited_once()
    if stage == "paid":
        assert decision.refund_scope == "partial"


async def test_pending_refund_blocks_even_a_standalone_catalog_shortcut(guest):
    guest.refund_confirmations.load.return_value = object()
    _router(guest, "shopping", refund_scope="other")
    decision = await guest.route(1, "帮我找机械键盘，预算200元，只看现货。", session_id=7)
    assert decision.refund_scope == "other" and not decision.fallback
    guest.provider.generate.assert_awaited_once()


@pytest.mark.parametrize(
    ("stage", "text"),
    [("cart", "结算"), ("quoted", "确认下单"), ("awaiting_payment", "确认付款")],
)
async def test_matching_staged_action_is_resolved_before_model_or_catalog(guest, stage, text):
    guest.purchases.active.return_value.stage = stage
    plan = await _plan_turn(_request(text), guest, 1, AsyncMock(return_value=False))
    assert plan.steps == ("shopping",)
    assert plan.decision.confidence == 1.0
    guest.provider.generate.assert_not_awaited()
    guest.purchases.discover_catalog.assert_not_awaited()


async def test_support_slot_owns_a_shared_confirmation_word(guest):
    guest.purchases.active.return_value.stage = "quoted"
    plan = await _plan_turn(_request("确认"), guest, 1, AsyncMock(return_value=True))
    assert plan.steps == ("support",)
    guest.provider.generate.assert_not_awaited()
    guest.purchases.active.assert_not_awaited()


async def test_catalog_lookup_preserves_separate_order_read(guest):
    _router(guest, "shopping")
    body = _request("查一下我的最近订单，帮我找机械键盘，预算200元")
    plan = await _plan_turn(body, guest, 1, AsyncMock(return_value=False))
    assert plan.steps == ("shopping", "recent_orders")
    assert plan.primary == "帮我找机械键盘，预算200元"
    assert plan.order_read.evidence == "查一下我的最近订单"


async def test_pending_support_preserves_original_text_and_discards_extracted_reads(guest):
    body = _request("查一下我的最近订单，帮我找机械键盘，预算200元")
    plan = await _plan_turn(body, guest, 1, AsyncMock(return_value=True))
    assert plan.steps == ("support",)
    assert plan.primary == body.message and plan.order_read is None
    guest.provider.generate.assert_not_awaited()
    guest.purchases.active.assert_not_awaited()


async def test_structured_approval_does_not_reinterpret_button_text(guest):
    body = _request(
        "确认模拟付款",
        approval_action={
            "action": "confirm_payment",
            "purchase_id": str(uuid4()),
            "purchase_version": 3,
            "generation": 1,
            "quote_hash": "example",
            "total_minor": 20000,
            "currency": "CNY",
        },
    )
    pending = AsyncMock(return_value=True)
    plan = await _plan_turn(body, guest, 1, pending)
    assert plan.steps == ("shopping",)
    pending.assert_not_awaited()
    guest.provider.generate.assert_not_awaited()
    guest.purchases.active.assert_not_awaited()


@pytest.mark.parametrize(
    "text",
    [
        "帮我转人工",
        "把“机械键盘价格不超过150元”翻译成英文。",
        'Translate "keyboard under 200 yuan" into French.',
    ],
)
async def test_complete_support_requests_never_enter_catalog(guest, text):
    decision = await guest.route(1, text, session_id=7)
    assert decision.layer == "rule_based" and decision.route == "support"
    guest.purchases.discover_catalog.assert_not_awaited()
    guest.provider.generate.assert_not_awaited()


@pytest.mark.parametrize(
    "text",
    ["你好，想看看机械键盘", "你好给我来两把机械键盘", "帮我翻译“价格”然后查一下机械键盘库存"],
)
async def test_partial_greeting_or_translation_cannot_swallow_shopping(guest, text):
    _router(guest, "shopping")
    decision = await guest.route(1, text, session_id=7)
    assert decision.route == "shopping" and not decision.layer
    guest.provider.generate.assert_awaited_once()


def test_guest_flags_are_independent_of_support_detector(monkeypatch):
    from app.services.intent.guest_funnel import get_guest_intent_funnel

    original = settings.INTENT_EXEMPLAR_ENABLED
    monkeypatch.setattr(settings, "GUEST_INTENT_FUNNEL_ENABLED", False)
    assert get_guest_intent_funnel() is None
    monkeypatch.setattr(settings, "GUEST_INTENT_FUNNEL_ENABLED", True)
    monkeypatch.setattr(settings, "GUEST_INTENT_VECTOR_ENABLED", False)
    assert get_guest_intent_funnel().recall is None
    monkeypatch.setattr(settings, "GUEST_INTENT_VECTOR_ENABLED", True)
    assert get_guest_intent_funnel().recall is not None
    assert original == settings.INTENT_EXEMPLAR_ENABLED


async def test_followup_requires_current_page_and_purchase_version(tmp_path, monkeypatch):
    from sqlalchemy import select

    from app.models.database.commerce import PurchaseSession
    from app.services.chat.coordination import SessionCoordinator
    from app.services.chat.persistence import ChatMessagePersister
    from app.tests.e2e.dialogue_eval import OFFERS
    from app.tests.e2e.shopping_eval import collect_turn, store

    monkeypatch.setattr(settings, "GUEST_INTENT_FUNNEL_ENABLED", True)
    async with store(False, tmp_path, OFFERS) as shop:
        _, _, _, _, _, ok = await collect_turn(
            shop,
            "帮我找云栖机械键盘，预算180元，看看价格。",
            {
                "tool": "search_products",
                "arguments": {"query": "云栖 机械键盘", "show_cards": True},
            },
            False,
            {},
        )
        assert ok
        async with shop.sessions() as db:
            owner = (await db.scalars(select(PurchaseSession.owner_user_id))).one()
        talk = CommerceConversation(
            shop.purchases,
            SessionCoordinator(shop.sessions),
            ChatMessagePersister(shop.sessions),
            provider=shop.llm,
            intent_funnel=GuestIntentFunnel(),
        )
        current = await shop.purchases.active(owner)
        session = shop.browser["session"]["id"]
        text = "刚才的预算改成110元，重新找一下。"
        assert (await talk.route(owner, text, session_id=session)).layer == "rule_based"
        for change in [{"version": current.version + 1}, {"purchase_id": str(uuid4())}]:
            monkeypatch.setattr(
                shop.purchases, "active", AsyncMock(return_value=current.model_copy(update=change))
            )
            assert (await talk.route(owner, text, session_id=session)).layer is None
