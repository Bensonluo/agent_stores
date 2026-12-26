"""Policy subquestions use the existing FAQ, retrieval and generation nodes."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.services.chat.chat_service import ChatService
from app.services.dialogue.graph import build_dialogue_graph
from app.services.dialogue.nodes import NO_EVIDENCE_RESPONSE, RETRIEVAL_DEGRADED_RESPONSE
from app.services.dialogue.tools import create_default_tool_registry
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


@pytest.mark.parametrize("failed", [False, True])
async def test_policy_rag_empty_and_failure_are_not_guessed(failed):
    search = SimpleNamespace(
        search=AsyncMock(side_effect=RuntimeError("offline") if failed else None, return_value=[])
    )
    llm = SimpleNamespace(generate=AsyncMock())
    answer, citations = await _service(search=search, llm=llm).answer_policy_question(
        "如何退货", 1, 1
    )
    assert answer == (RETRIEVAL_DEGRADED_RESPONSE if failed else NO_EVIDENCE_RESPONSE)
    assert citations == []
    llm.generate.assert_not_awaited()


async def test_opened_product_question_falls_back_to_cited_general_returns_policy(monkeypatch):
    monkeypatch.setattr("app.services.chat.chat_service.settings.FAQ_ENABLED", True)
    search = SimpleNamespace(search=AsyncMock(return_value=[]))
    answer, citations = await _service(search=search).answer_policy_question(
        "耳机拆封试听后能退吗？", 1, 1
    )
    assert "具体商品拆封后是否可退，请先核实" in answer
    assert citations[0]["faq_id"] == "guest_returns_policy"
