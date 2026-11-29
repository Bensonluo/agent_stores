"""Tool-selection index and the agent loop's two-stage wiring.

Fake embedding service only at the network seam (keyword-axis unit
vectors, deterministic). Pinned: recall narrows the schemas the model
sees, misses and failures fall back to full injection, small registries
never consult the selector, and a failed index build backs off and
recovers instead of latching off.
"""

import asyncio
import json
from typing import Any

from app.services.agent import AgentService
from app.services.agent.tool_catalog import GeneratedToolStore, build_generated_registry
from app.services.agent.tool_index import ToolSelectionIndex, _tokenize
from app.services.dialogue.tools import ToolRegistry
from app.services.llm.base import LLMResponse


class KeywordEmbedder:
    """Unit vectors keyed by domain-word presence, deterministic."""

    def __init__(self, axes: dict[str, int], fail_first_calls: int = 0) -> None:
        self.axes = axes
        self.dim = len(axes) + 1
        self._fail_first_calls = fail_first_calls
        self.calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        vector = [1.0 if keyword in lowered else 0.0 for keyword in self.axes]
        vector.append(1.0)  # bias dimension avoids all-zero norms
        return vector

    async def embed(self, texts: list[str]):
        self.calls.append(list(texts))
        if self._fail_first_calls > 0:
            self._fail_first_calls -= 1
            raise RuntimeError("embedder down")

        class Result:
            def __init__(self, embeddings: list[list[float]]) -> None:
                self.embeddings = embeddings
                self.model = "fake"
                self.dimensions = len(embeddings[0]) if embeddings else 0
                self.tokens_used = 0

        return Result([self._vector(text) for text in texts])


def _index(embedder: KeywordEmbedder, **kwargs: Any) -> ToolSelectionIndex:
    registry = build_generated_registry(GeneratedToolStore())
    defaults: dict[str, Any] = {"top_k": 8}
    defaults.update(kwargs)
    return ToolSelectionIndex(embedder, registry, **defaults)


class TestTokenizer:
    def test_ascii_words_and_cjk_bigrams(self):
        tokens = _tokenize("物流到哪了 SF123")
        assert {"物流", "流到", "到哪", "哪了", "sf123"} <= tokens


class TestSelectionLegs:
    async def test_keyword_leg_surfaces_identifier_hits(self):
        """Exact identifier query: keyword leg alone must rank it top."""
        embedder = KeywordEmbedder({"whatever": 0})
        index = _index(embedder)
        names = await index.select("帮我看看轨迹检查点")
        assert names, "recall must propose candidates when built"
        assert names[0] == "logistics.trace_shipment_checkpoint"

    async def test_vector_leg_matches_axis_word(self):
        embedder = KeywordEmbedder({"轨迹": 0, "发票": 1})
        index = _index(embedder)
        names = await index.select("查一下轨迹")
        assert "logistics.trace_shipment_checkpoint" in names[:3]
        names_invoice = await index.select("我要开发票下载发票pdf")
        assert "payments.download_invoice_pdf" in names_invoice[:3]

    async def test_top_k_bounds_result(self):
        embedder = KeywordEmbedder({"轨迹": 0})
        index = _index(embedder, top_k=5)
        names = await index.select("轨迹")
        assert 1 <= len(names) <= 5

    async def test_rrf_prefers_both_leg_winners(self):
        embedder = KeywordEmbedder({"轨迹": 0, "发票": 1})
        index = _index(embedder)
        names = await index.select("轨迹")
        # A tool top-ranked by both legs fuses above single-leg winners.
        assert names[0] == "logistics.trace_shipment_checkpoint"

    async def test_empty_query_is_noop_without_embedder_call(self):
        embedder = KeywordEmbedder({"x": 0})
        index = _index(embedder)
        assert await index.select("   ") == []
        assert embedder.calls == []

    async def test_registry_without_schemas_selects_nothing(self):
        registry = ToolRegistry()  # nothing exportable
        index = ToolSelectionIndex(KeywordEmbedder({"x": 0}), registry)
        assert await index.select("轨迹") == []

    async def test_index_recovers_after_build_failure(self):
        """The no-latch regression pin (mirrors intent exemplar store)."""
        embedder = KeywordEmbedder({"轨迹": 0}, fail_first_calls=1)
        index = _index(embedder, retry_backoff_seconds=0.02)
        assert await index.select("轨迹") == []  # degraded this turn
        assert index._vectors is None  # retryable, not latched to []
        await asyncio.sleep(0.05)
        names = await index.select("轨迹")
        assert names and names[0] == "logistics.trace_shipment_checkpoint"
        assert index._consecutive_build_failures == 0


# ---------------------------------------------------------------------------
# AgentService two-stage wiring
# ---------------------------------------------------------------------------


class ScriptedLLM:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def generate_with_tools(self, messages: Any, tools: Any) -> LLMResponse:
        self.requests.append({"messages": list(messages), "tools": tools})
        return LLMResponse(content="好的", model="fake")


class FakeSelector:
    def __init__(self, outcome: list[str] | None = None, error: Exception | None = None) -> None:
        self.outcome = outcome if outcome is not None else []
        self.error = error
        self.calls: list[str] = []

    async def select(self, query: str) -> list[str]:
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        return self.outcome


def _big_registry() -> ToolRegistry:
    return build_generated_registry(GeneratedToolStore())  # 150 tools > threshold


def _service(
    llm: ScriptedLLM,
    registry: ToolRegistry,
    selector: FakeSelector | None,
    max_steps: int = 1,
) -> AgentService:
    return AgentService(
        llm_service=llm,
        tool_registry=registry,
        max_steps=max_steps,
        tool_selector=selector,
        full_injection_threshold=30,
    )


class TestAgentTwoStageWiring:
    async def test_selection_narrows_prompt_schemas(self):
        llm = ScriptedLLM()
        selector = FakeSelector(outcome=["logistics.trace_shipment_checkpoint"])
        await _service(llm, _big_registry(), selector).run("物流到哪了")
        offered = [t["function"]["name"] for t in llm.requests[0]["tools"]]
        assert offered == ["logistics.trace_shipment_checkpoint"]
        assert selector.calls == ["物流到哪了"]

    async def test_recall_miss_falls_back_to_full_injection(self):
        llm = ScriptedLLM()
        selector = FakeSelector(outcome=[])
        await _service(llm, _big_registry(), selector).run("物流到哪了")
        assert len(llm.requests[0]["tools"]) == 150

    async def test_selector_exception_falls_back_to_full_injection(self):
        llm = ScriptedLLM()
        selector = FakeSelector(error=RuntimeError("index exploded"))
        result = await _service(llm, _big_registry(), selector).run("物流到哪了")
        assert result.response == "好的"
        assert len(llm.requests[0]["tools"]) == 150

    async def test_small_registry_never_consults_selector(self):
        llm = ScriptedLLM()
        selector = FakeSelector(outcome=["anything"])
        registry = build_generated_registry(GeneratedToolStore(), max_tools=10)
        await _service(llm, registry, selector).run("物流到哪了")
        assert selector.calls == []  # below threshold: legacy behavior
        assert len(llm.requests[0]["tools"]) == 10

    async def test_no_selector_legacy_behavior(self):
        llm = ScriptedLLM()
        registry = _big_registry()
        await _service(llm, registry, None).run("物流到哪了")
        assert len(llm.requests[0]["tools"]) == 150

    async def test_selected_tools_remain_executable(self):
        """Narrowed schema must not break the loop's execution path."""

        class TwoStepLLM(ScriptedLLM):
            async def generate_with_tools(self, messages: Any, tools: Any) -> LLMResponse:
                self.requests.append({"messages": list(messages), "tools": tools})
                if len(self.requests) == 1:
                    return LLMResponse(
                        content="",
                        model="fake",
                        tool_calls=[
                            {
                                "id": "c1",
                                "name": "logistics.trace_shipment_checkpoint",
                                "arguments": json.dumps({"shipment_id": "SF1"}),
                            }
                        ],
                    )
                return LLMResponse(content="轨迹已查到", model="fake")

        two_step = TwoStepLLM()
        selector = FakeSelector(outcome=["logistics.trace_shipment_checkpoint"])
        # Two rounds: one to request the tool, one to answer from its result.
        result = await _service(two_step, _big_registry(), selector, max_steps=2).run("轨迹查询")
        assert result.response == "轨迹已查到"
        assert result.executed_tools == ["logistics.trace_shipment_checkpoint"]
