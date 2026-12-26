"""A search hit and a meta label both require context before they can answer."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.runnables import RunnableConfig

from app.config.settings import settings
from app.services.dialogue.i18n import (
    GENERAL_KNOWLEDGE_DISCLAIMER,
    NO_EVIDENCE,
    NO_PENDING_ACTION,
    RETRIEVAL_DEGRADED,
)
from app.services.dialogue.nodes import NodeFactory
from app.services.dialogue.state import DialogueState
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS
from app.services.llm.base import LLMMessage, LLMResponse
from app.services.retrieval.vector_base import SearchResult
from app.tests.unit.services.chat.test_mixed_policy_nodes import _service

DEMO: dict[str, Any] = {
    "document_id": "visitor_dev_returns_policy_zh",
    "content": "legacy store copy",
}
GUEST: RunnableConfig = {"configurable": {"guest_support": True}}


def _answers(*contents: str) -> SimpleNamespace:
    return SimpleNamespace(
        generate=AsyncMock(side_effect=[LLMResponse(content=s, model="fake") for s in contents])
    )


def _node(llm: Any) -> NodeFactory:
    node = getattr(_service(llm=llm).graph, "_policy_node_factory", None)
    assert isinstance(node, NodeFactory)
    return node


def _turn(message: str) -> DialogueState:
    return {
        "message": message,
        "intent": "unknown",
        "retrieval_ran": True,
        "retrieved_docs": [DEMO],
        "sources": [DEMO["document_id"]],
    }


@pytest.mark.parametrize(
    "raw", ["[]", '["unpublished"]', '["chitchat", "returns_policy"]', "free text"]
)
async def test_irrelevant_singleton_cannot_become_an_answer(raw: str) -> None:
    model = _answers(raw)
    result = await _node(model).generate_response_node(_turn("Do you rent bikes?"), GUEST)
    model.generate.assert_awaited_once()
    assert result["response"] == NO_EVIDENCE["en"]
    assert not any(result[k] for k in ("sources", "citations", "retrieved_docs"))


@pytest.mark.parametrize(
    ("question", "topic", "key"),
    [
        ("Does the store accept a return?", "returns_policy", "returns_policy_en"),
        ("在哪里反馈我的建议？", "complaint_channel", "complaint_channel"),
    ],
)
async def test_selected_active_revision_is_the_only_evidence(
    question: str, topic: str, key: str
) -> None:
    model = _answers(f'["{topic}", "{topic}"]')
    result = await _node(model).generate_response_node(_turn(question), GUEST)
    model.generate.assert_awaited_once()
    assert result["response"] == GUEST_FAQ_ANSWERS[key]
    assert result["sources"] == [f"faq:guest_{key}"]
    assert [c["faq_id"] for c in result["citations"]] == [f"guest_{key}"]
    assert [d["content"] for d in result["retrieved_docs"]] == [result["response"]]
    assert all(DEMO["content"] not in m.content for m in model.generate.await_args.args[0])


async def test_disabled_faq_or_missing_model_never_selects_the_first_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _turn("可以使用礼品卡吗？")
    assert (await _node(None).generate_response_node(turn, GUEST))["response"] == NO_EVIDENCE["zh"]
    model = _answers('["returns_policy"]')
    monkeypatch.setattr(settings, "FAQ_ENABLED", False)
    result = await _node(model).generate_response_node(turn, GUEST)
    assert result["response"] == NO_EVIDENCE["zh"] and not result["citations"]
    model.generate.assert_not_awaited()


async def test_selector_outage_does_not_look_like_a_missing_policy() -> None:
    model = SimpleNamespace(generate=AsyncMock(side_effect=RuntimeError("unavailable")))
    result = await _node(model).generate_response_node(_turn("Does shipping cost extra?"), GUEST)
    assert result["response"] == RETRIEVAL_DEGRADED["en"]
    assert result["retrieval_degraded"] and not result["citations"]


async def test_mixed_external_document_keeps_its_own_citation() -> None:
    turn = _turn("Where is the manual?")
    turn["retrieved_docs"].append({"document_id": "product-manual", "content": "Under the lid."})
    model = _answers("[]", "Under the lid.")
    result = await _node(model).generate_response_node(turn, GUEST)
    assert result["response"] == "Under the lid."
    assert [c["document_id"] for c in result["citations"]] == ["product-manual"]
    assert result["sources"] == ["product-manual"]
    assert [d["document_id"] for d in result["retrieved_docs"]] == ["product-manual"]
    assert not any("7 days" in m.content for m in model.generate.await_args.args[0])


@pytest.mark.parametrize(
    ("question", "lane", "answer"),
    [
        ("邻居可以送花吗？", "chitchat", "不妨先了解对方喜欢什么。"),
        ("没有自信是不是就学不好歌？", "chitchat", "你可以从一小段旋律开始。"),
        ("Why does snow melt?", "general_knowledge", "Ice absorbs heat."),
    ],
)
async def test_guest_graph_handles_embedded_control_and_emits_only_the_actual_reply(
    question: str, lane: str, answer: str
) -> None:
    search = SimpleNamespace(search=AsyncMock(return_value=[SearchResult(**DEMO, score=0.8)]))
    model = _answers(f'["{lane}"]', answer)
    queue: asyncio.Queue[Any] = asyncio.Queue()
    result = await _service(search=search, llm=model).graph.ainvoke(
        {"message": question, "session_id": 1},
        {"configurable": {"guest_support": True, "thread_id": "one", "stream_queue": queue}},
    )
    expected = (
        GENERAL_KNOWLEDGE_DISCLAIMER["en"] + answer if lane == "general_knowledge" else answer
    )
    assert result["intent"] == lane and result["response"] == expected
    assert not result["retrieval_ran"]
    assert not any(result[k] for k in ("sources", "citations", "retrieved_docs", "executed_tools"))
    assert queue.get_nowait() == expected and queue.empty()


async def test_policy_subquestion_does_not_generate_an_unrelated_chat_answer() -> None:
    model = _answers('["chitchat"]')
    search = SimpleNamespace(search=AsyncMock(return_value=[SearchResult(**DEMO, score=0.8)]))
    reply, citations = await _service(search=search, llm=model).answer_policy_question(
        "General policy?", 1, 1
    )
    assert reply == NO_EVIDENCE["en"] and not citations
    model.generate.assert_awaited_once()


@pytest.mark.parametrize(
    ("text", "lang"),
    [("yes", "en"), ("确认", "zh"), ("不是", "zh"), ("no", "en"), ("cancel", "en")],
)
async def test_bare_guest_control_without_a_target_never_claims_success(
    text: str, lang: str
) -> None:
    result = await _service().graph.ainvoke(
        {"message": text, "session_id": 1},
        {"configurable": {"guest_support": True, "thread_id": "one"}},
    )
    assert not result["executed_tools"]
    assert result["response"] == NO_PENDING_ACTION[lang]


async def test_active_confirmation_is_still_cancellable() -> None:
    result = await _node(None).generate_response_node(
        {"intent": "deny", "message": "no", "pending_confirmation": {"intent": "return"}},
        GUEST,
    )
    assert result["pending_confirmation"] is None and "cancelled" in result["response"]


@pytest.mark.parametrize("degraded", [True, False])
async def test_empty_index_checks_topic_only_when_search_is_healthy(degraded: bool) -> None:
    model = _answers('["chitchat"]', "Happy to listen.")
    turn = _turn("Can I share a story?")
    turn.update({"retrieved_docs": [], "sources": [], "retrieval_degraded": degraded})
    result = await _node(model).generate_response_node(turn, GUEST)
    if degraded:
        assert result["response"] == RETRIEVAL_DEGRADED["en"]
        model.generate.assert_not_awaited()
    else:
        assert result["response"] == "Happy to listen."
        assert not result["retrieval_ran"] and not result["citations"]


async def test_prior_policy_is_context_only_when_the_user_changes_topics() -> None:
    model = _answers('["chitchat"]', "I hope we can talk soon.")
    node = _node(model)
    history = [
        LLMMessage(role="user", content="What is your returns policy?"),
        LLMMessage(role="assistant", content=GUEST_FAQ_ANSWERS["returns_policy_en"]),
    ]
    node._history_provider = AsyncMock(return_value=history)
    turn = _turn("New topic. Help me write a short apology.")
    turn["turn_id"] = "switch"
    result = await node.generate_response_node(turn, GUEST)
    assert result["response"] == "I hope we can talk soon."
    assert not result["sources"] and not result["citations"]
    assert result["shared_cache_blocked"]
    assert model.generate.await_args_list[0].args[0][-1].content == turn["message"]
    node._history_provider.assert_awaited_once()
