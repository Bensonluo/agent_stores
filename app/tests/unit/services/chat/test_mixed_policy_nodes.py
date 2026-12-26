"""Policy subquestions use the existing FAQ, retrieval and generation nodes."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.services.chat.chat_service import ChatService
from app.services.dialogue.graph import build_dialogue_graph
from app.services.dialogue.nodes import NO_EVIDENCE_RESPONSE, RETRIEVAL_DEGRADED_RESPONSE
from app.services.dialogue.tools import create_default_tool_registry
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS
from app.services.intent.rule_based import RuleBasedIntentDetector
from app.services.llm.base import LLMResponse
from app.services.retrieval.vector_base import SearchResult


def _service(*, faq: Any = None, search: Any = None, llm: Any = None) -> ChatService:
    graph = build_dialogue_graph(
        intent_detector=RuleBasedIntentDetector(),
        slot_filler=None,
        tool_registry=create_default_tool_registry(),
        retrieval_pipeline={"hybrid_search": search} if search else None,
        llm_service=llm,
        faq_service=faq,
    )
    assert getattr(graph, "_policy_node_factory", None) is not None
    return ChatService(graph=graph)


async def test_policy_faq_hit_uses_real_faq_node_and_skips_retrieval():
    faq = SimpleNamespace(
        match=AsyncMock(
            return_value=SimpleNamespace(
                faq_id="returns", question="如何退货", answer="请查看退货说明。"
            )
        )
    )
    search = SimpleNamespace(search=AsyncMock())
    answer, citations = await _service(faq=faq, search=search).answer_policy_question(
        "如何退货", 1, 1
    )
    assert answer == "请查看退货说明。"
    assert citations[0]["faq_id"] == "returns"
    search.search.assert_not_awaited()


async def test_mixed_policy_uses_public_demo_faq_and_its_citation():
    faq = SimpleNamespace(
        match=AsyncMock(
            return_value=SimpleNamespace(
                faq_id="delivery_scope", question="配送范围和运费", answer="满 99 元包邮。"
            )
        )
    )
    answer, citations = await _service(faq=faq).answer_policy_question("运费多少", 1, 1)
    assert "模拟报价" in answer
    assert "99" not in answer
    assert citations[0]["faq_id"] == "guest_delivery_scope"
    assert citations[0]["excerpt"] == answer


async def test_policy_rag_answer_preserves_actual_retrieved_citation():
    search = SimpleNamespace(
        search=AsyncMock(
            return_value=[
                SearchResult(
                    document_id="return-doc",
                    content="符合条件可以退货。",
                    score=0.9,
                    metadata={"title": "退货政策"},
                )
            ]
        )
    )
    llm = SimpleNamespace(
        generate=AsyncMock(return_value=LLMResponse(content="符合条件可以退货。", model="test"))
    )
    answer, citations = await _service(search=search, llm=llm).answer_policy_question(
        "如何退货", 1, 1
    )
    assert answer == "符合条件可以退货。"
    assert citations[0]["document_id"] == "return-doc"
    assert citations[0]["excerpt"] == "符合条件可以退货。"
    messages = llm.generate.await_args.args[0]
    assert any("价格提醒目前不对访客开放" in message.content for message in messages)


@pytest.mark.parametrize(
    ("question", "key"),
    [
        ("Will there be real shipping in this demo?", "track_shipping_en"),
        ("这里能开具电子发票吗？", "invoice"),
        ("这里能用优惠券吗？", "coupon_rules"),
    ],
)
async def test_recognized_policy_subquestion_uses_active_revision_without_duplicate_lookup(
    question, key, monkeypatch
):
    monkeypatch.setattr("app.services.faq.visitor_policy.settings.FAQ_ENABLED", True)
    faq = SimpleNamespace(match=AsyncMock())
    search = SimpleNamespace(search=AsyncMock())
    llm = SimpleNamespace(generate=AsyncMock())
    answer, citations = await _service(faq=faq, search=search, llm=llm).answer_policy_question(
        question, 1, 1
    )
    assert answer == GUEST_FAQ_ANSWERS[key]
    assert [citation["faq_id"] for citation in citations] == [f"guest_{key}"]
    faq.match.assert_not_awaited()
    search.search.assert_not_awaited()
    llm.generate.assert_not_awaited()


async def test_partially_available_published_policy_discloses_the_missing_answer(monkeypatch):
    from app.services.faq.visitor_policy import published_topics

    monkeypatch.setattr("app.services.faq.visitor_policy.settings.FAQ_ENABLED", True)
    available = published_topics(("invoice",), english=False)
    monkeypatch.setattr(
        "app.services.faq.visitor_policy.published_topics", lambda *_args, **_kwargs: available
    )
    faq = SimpleNamespace(match=AsyncMock())
    search = SimpleNamespace(search=AsyncMock())
    llm = SimpleNamespace(generate=AsyncMock())
    answer, citations = await _service(faq=faq, search=search, llm=llm).answer_policy_question(
        "这里能开具电子发票吗？这里能用优惠券吗？", 1, 1
    )
    assert GUEST_FAQ_ANSWERS["invoice"] in answer and "其余政策问题" in answer
    assert [citation["faq_id"] for citation in citations] == ["guest_invoice"]
    faq.match.assert_not_awaited()
    search.search.assert_not_awaited()
    llm.generate.assert_not_awaited()


async def test_empty_policy_index_checks_active_revisions(monkeypatch):
    monkeypatch.setattr("app.services.faq.visitor_policy.settings.FAQ_ENABLED", True)
    faq = SimpleNamespace(match=AsyncMock(return_value=None))
    search = SimpleNamespace(search=AsyncMock(return_value=[]))
    llm = SimpleNamespace(
        generate=AsyncMock(return_value=LLMResponse(content='["modify_address"]', model="fake"))
    )
    answer, citations = await _service(faq=faq, search=search, llm=llm).answer_policy_question(
        "How do I change my shipping address?", 1, 1
    )
    assert answer == GUEST_FAQ_ANSWERS["modify_address_en"]
    assert [citation["faq_id"] for citation in citations] == ["guest_modify_address_en"]
    faq.match.assert_awaited_once()
    search.search.assert_awaited_once()
    llm.generate.assert_awaited_once()


@pytest.mark.parametrize("failed", [False, True])
async def test_policy_rag_empty_and_failure_are_not_guessed(failed, monkeypatch):
    monkeypatch.setattr("app.services.faq.visitor_policy.settings.FAQ_ENABLED", True)
    search = SimpleNamespace(
        search=AsyncMock(side_effect=RuntimeError("offline") if failed else None, return_value=[])
    )
    llm = SimpleNamespace(generate=AsyncMock(return_value=LLMResponse(content="[]", model="fake")))
    answer, citations = await _service(search=search, llm=llm).answer_policy_question(
        "如何退货", 1, 1
    )
    assert answer == (RETRIEVAL_DEGRADED_RESPONSE if failed else NO_EVIDENCE_RESPONSE)
    assert citations == []
    if failed:
        llm.generate.assert_not_awaited()
    else:
        llm.generate.assert_awaited_once()


async def test_opened_product_question_falls_back_to_cited_general_returns_policy(monkeypatch):
    monkeypatch.setattr("app.services.chat.chat_service.settings.FAQ_ENABLED", True)
    search = SimpleNamespace(search=AsyncMock(return_value=[]))
    answer, citations = await _service(search=search).answer_policy_question(
        "耳机拆封试听后能退吗？", 1, 1
    )
    assert "具体商品拆封后是否可退，请先核实" in answer
    assert citations[0]["faq_id"] == "guest_returns_policy"


async def test_empty_policy_subquestion_does_not_switch_to_direct_chat(monkeypatch):
    monkeypatch.setattr("app.services.faq.visitor_policy.settings.FAQ_ENABLED", True)
    from app.services.dialogue.i18n import NO_EVIDENCE

    search = SimpleNamespace(search=AsyncMock(return_value=[]))
    llm = SimpleNamespace(
        generate=AsyncMock(return_value=LLMResponse(content='["chitchat"]', model="fake"))
    )
    answer, citations = await _service(search=search, llm=llm).answer_policy_question(
        "What about the weather?", 1, 1
    )
    assert answer == NO_EVIDENCE["en"]
    assert citations == []
    llm.generate.assert_awaited_once()
