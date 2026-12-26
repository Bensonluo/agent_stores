"""FAQ node: hit/miss routing, provenance, guardrail, graph-level flow.

Pinned contract: a curated hit ends the turn with the pre-approved
answer (no retrieval, no LLM) and carries ``faq:<id>`` provenance;
every miss path — unwired service, below threshold, embedding failure
— continues into the RAG pipeline unchanged. The output guardrail
runs on hits like on every user-facing response.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from app.services.dialogue.nodes import NO_EVIDENCE_RESPONSE, NodeFactory
from app.services.dialogue.tools import create_default_tool_registry
from app.services.faq import FAQEntry, FAQService
from app.services.guardrails.base import GuardrailService


class FakeEmbeddings:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = dict(mapping)

    async def embed(self, texts):
        vectors = [self.mapping.get(t, [0.7, 0.7]) for t in texts]
        return SimpleNamespace(embeddings=vectors)


FAQ_HIT = FAQEntry(
    faq_id="returns_policy",
    question="退货政策是什么",
    answer="支持 7 天无理由退货。",
)
FAQ_OTHER = FAQEntry(
    faq_id="refund_timeline",
    question="退款多久到账",
    answer="1-3 个工作日原路退回。",
)
EMBED_MAP = {
    FAQ_HIT.question: [1.0, 0.0],
    FAQ_OTHER.question: [0.0, 1.0],
}


def _faq_service(threshold: float = 0.8) -> FAQService:
    return FAQService(FakeEmbeddings(EMBED_MAP), [FAQ_HIT, FAQ_OTHER], threshold)


def _make_factory(
    faq_service: FAQService | None = None,
    guardrail_service: GuardrailService | None = None,
) -> NodeFactory:
    intent_detector = Mock()
    intent_detector.detect_with_confidence = AsyncMock()
    return NodeFactory(
        intent_detector=intent_detector,
        slot_filler=Mock(),
        tool_registry=Mock(),
        retrieval_pipeline={},
        llm_service=None,
        guardrail_service=guardrail_service,
        graph_retrieval_service=None,
        handoff_service=None,
        faq_service=faq_service,
    )


def _guardrail(blocked: bool = False, sanitized: str | None = None) -> Mock:
    guardrail = Mock()
    guardrail.check_output = Mock(
        return_value=SimpleNamespace(was_blocked=blocked, sanitized_content=sanitized)
    )
    return guardrail


# ── Node-level behavior ────────────────────────────────────────────────────


class TestFaqLookupNode:
    @pytest.mark.parametrize(
        ("faq_id", "expected", "forbidden"),
        [
            ("returns_policy", "模拟整单退款", "我的订单"),
            ("refund_timeline", "模拟操作", "工作日"),
            ("delivery_scope", "模拟报价", "99"),
            ("track_shipping", "不进行实际发货", "运单号"),
            ("returns_policy_en", "simulated full-order refunds", "My Orders"),
            ("refund_timeline_en", "no real money moves", "business days"),
            ("delivery_scope_en", "checkout quote", "99"),
            ("track_shipping_en", "not actually shipped", "tracking number"),
        ],
    )
    async def test_public_faq_topics_match_demo_capabilities(self, faq_id, expected, forbidden):
        entry = FAQEntry(faq_id=faq_id, question="test question", answer="generic answer")
        factory = _make_factory(
            faq_service=Mock(spec=FAQService, match=AsyncMock(return_value=entry))
        )
        result = await factory.faq_lookup_node(
            {"message": "test question"}, {"configurable": {"guest_support": True}}
        )
        assert expected in result["response"]
        assert forbidden not in result["response"]
        assert result["citations"][0]["faq_id"] == "guest_" + faq_id
        assert result["citations"][0]["excerpt"] == result["response"]

    async def test_guest_answer_is_scoped_and_cites_the_displayed_text(self):
        factory = _make_factory(faq_service=_faq_service())
        normal = await factory.faq_lookup_node({"message": "退货政策是什么"})
        guest = await factory.faq_lookup_node(
            {"message": "退货政策是什么"}, {"configurable": {"guest_support": True}}
        )
        again = await factory.faq_lookup_node({"message": "退货政策是什么"})
        assert normal["response"] == again["response"] == FAQ_HIT.answer
        assert "模拟整单退款" in guest["response"]
        assert guest["sources"] == ["faq:guest_returns_policy"]
        assert guest["citations"][0]["excerpt"] == guest["response"]
        assert guest["citations"][0]["version_id"] != normal["citations"][0]["version_id"]

    async def test_guest_bypasses_shared_answer_cache(self):
        factory = _make_factory(faq_service=_faq_service())
        factory._answer_cache = Mock(get=AsyncMock())
        result = await factory.answer_cache_lookup_node(
            {"message": "退款多久到账"}, {"configurable": {"guest_support": True}}
        )
        assert result == {"route_after_cache": "miss", "shared_cache_blocked": True}
        factory._answer_cache.get.assert_not_awaited()

    async def test_hit_serves_curated_answer_with_provenance(self):
        factory = _make_factory(faq_service=_faq_service())

        updates = await factory.faq_lookup_node({"message": "退货政策是什么"})

        assert updates["route_after_faq"] == "hit"
        assert updates["response"] == FAQ_HIT.answer
        assert updates["sources"] == ["faq:returns_policy"]

    async def test_miss_continues_to_rag(self):
        factory = _make_factory(faq_service=_faq_service())

        updates = await factory.faq_lookup_node({"message": "这款手机的芯片型号是什么"})

        assert updates == {"route_after_faq": "miss"}

    async def test_unwired_service_misses(self):
        factory = _make_factory(faq_service=None)
        assert await factory.faq_lookup_node({"message": "退货政策是什么"}) == {
            "route_after_faq": "miss"
        }

    async def test_service_failure_misses(self):
        broken = Mock()
        broken.match = AsyncMock(side_effect=RuntimeError("boom"))
        factory = _make_factory(faq_service=broken)

        updates = await factory.faq_lookup_node({"message": "退货政策是什么"})
        assert updates == {"route_after_faq": "miss"}

    async def test_blocked_output_replaced(self):
        factory = _make_factory(
            faq_service=_faq_service(), guardrail_service=_guardrail(blocked=True)
        )

        updates = await factory.faq_lookup_node({"message": "退货政策是什么"})
        assert "安全检查" in updates["response"]

    async def test_sanitized_output_replaced(self):
        factory = _make_factory(
            faq_service=_faq_service(), guardrail_service=_guardrail(sanitized="脱敏后的答案")
        )

        updates = await factory.faq_lookup_node({"message": "退货政策是什么"})
        assert updates["response"] == "脱敏后的答案"

    def test_route_after_faq(self):
        assert NodeFactory.route_after_faq({"route_after_faq": "hit"}) == "hit"
        assert NodeFactory.route_after_faq({}) == "miss"


# ── Full graph: FAQ hit skips retrieval + LLM; miss runs RAG ───────────────


def _build_graph(faq_service: FAQService | None, hybrid_search: Any) -> Any:
    from app.services.dialogue.graph import build_dialogue_graph

    detector = Mock()
    detector.detect_with_confidence = AsyncMock(
        return_value=Mock(intent=Mock(value="faq"), confidence=0.99)
    )
    llm = Mock()
    llm.generate = AsyncMock(return_value=SimpleNamespace(content="RAG 生成的回答"))
    return build_dialogue_graph(
        intent_detector=detector,
        slot_filler=None,
        tool_registry=create_default_tool_registry(),
        retrieval_pipeline={"hybrid_search": hybrid_search},
        llm_service=llm,
        faq_service=faq_service,
    )


class TestGraphFaqFlow:
    async def test_hit_never_touches_retrieval_or_llm(self):
        hybrid = Mock()
        hybrid.search = AsyncMock(return_value=[])
        graph = _build_graph(_faq_service(), hybrid)

        turn = await graph.ainvoke(
            {"message": "退货政策是什么", "session_id": 1, "user_id": 1},
            {"configurable": {"thread_id": "faq-hit-1"}},
        )

        assert turn["response"] == FAQ_HIT.answer
        assert turn["sources"] == ["faq:returns_policy"]
        hybrid.search.assert_not_awaited()

    async def test_miss_flows_into_rag(self):
        hybrid = Mock()
        hybrid.search = AsyncMock(return_value=[])
        graph = _build_graph(_faq_service(), hybrid)

        turn = await graph.ainvoke(
            {"message": "这款手机的芯片型号是什么", "session_id": 1, "user_id": 1},
            {"configurable": {"thread_id": "faq-miss-1"}},
        )

        # Miss reaches the hybrid leg, and with an empty KB the turn
        # ends in the deterministic no-evidence branch (review #6) —
        # not a free LLM generation over no context.
        hybrid.search.assert_awaited_once()
        assert turn["response"] == NO_EVIDENCE_RESPONSE
