"""Prompt-variant registry: assignment is a pure, stable, validated function.

These tests pin the contract everything else rests on: the same session
always gets the same variant (across calls, and across processes — the
hash is unsalted), shares are honoured at the bucket level, shadow
variants never serve, and a broken registry file can only ever degrade
to the default — never to an exception on the chat path.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.services.dialogue.variants import (
    _BUCKETS,
    ShadowLog,
    ShadowRecord,
    Variant,
    VariantRegistry,
    _bucket_for,
)

DEFAULT = Variant(id="base", system_prompt="你是客服助手。", share=1.0)


def _registry(*experiments: Variant) -> VariantRegistry:
    return VariantRegistry(DEFAULT, experiments)


def _distribution(registry: VariantRegistry, sessions: int = 20_000) -> dict[str, int]:
    counts: dict[str, int] = {}
    for session in range(1, sessions + 1):
        counts[registry.resolve(session).serving_id] = (
            counts.get(registry.resolve(session).serving_id, 0) + 1
        )
    return counts


class TestStability:
    def test_same_session_same_variant_every_call(self) -> None:
        registry = _registry(Variant("terser", "简短回答。", share=0.5))
        for session in (1, 7, 12345, 999_999):
            first = registry.resolve(session).serving_id
            assert all(registry.resolve(session).serving_id == first for _ in range(5))

    def test_bucket_is_unsalted_and_reproducible(self) -> None:
        """Python's hash() is salted per process; the bucket must not be."""
        assert _bucket_for(42) == _bucket_for(42)
        assert 0 <= _bucket_for(0) < _BUCKETS
        assert (
            _bucket_for(42)
            == int(__import__("hashlib").sha256(b"variant:42").hexdigest()[:8], 16) % _BUCKETS
        )

    def test_negative_and_zero_session_ids_do_not_crash(self) -> None:
        registry = _registry(Variant("b", "x", share=0.3))
        assert registry.resolve(0).serving.id in {"base", "b"}
        assert registry.resolve(-5).serving.id in {"base", "b"}


class TestShares:
    def test_share_zero_never_serves(self) -> None:
        registry = _registry(Variant("never", "x", share=0.0))
        assert _distribution(registry) == {"base": 20_000}

    def test_share_one_always_serves(self) -> None:
        registry = _registry(Variant("always", "x", share=1.0))
        assert _distribution(registry) == {"always": 20_000}

    @pytest.mark.parametrize("share", [0.1, 0.25, 0.5])
    def test_realised_share_matches_configured(self, share: float) -> None:
        registry = _registry(Variant("exp", "x", share=share))
        counts = _distribution(registry)
        realised = counts["exp"] / 20_000
        assert abs(realised - share) < 0.02, (share, realised)

    def test_default_absorbs_the_remainder(self) -> None:
        registry = _registry(Variant("a", "x", share=0.2), Variant("b", "y", share=0.3))
        counts = _distribution(registry)
        assert sum(counts.values()) == 20_000
        # Each arm lands on its own configured share within sampling noise.
        assert abs(counts["base"] / 20_000 - 0.5) < 0.02
        assert abs(counts["a"] / 20_000 - 0.2) < 0.02
        assert abs(counts["b"] / 20_000 - 0.3) < 0.02

    def test_equal_shares_split_evenly(self) -> None:
        registry = _registry(Variant("a", "x", share=0.25), Variant("b", "y", share=0.25))
        counts = _distribution(registry)
        # Independent sampling noise on each arm; the difference of two
        # 25% arms over 20k sessions stays well within 3 points.
        assert abs(counts["a"] - counts["b"]) / 20_000 < 0.03

    def test_shares_above_one_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="above 1.0"):
            _registry(Variant("a", "x", share=0.7), Variant("b", "y", share=0.7))

    def test_variant_share_out_of_range_rejected(self) -> None:
        with pytest.raises(ValueError, match="share"):
            Variant("bad", "x", share=1.5)

    def test_empty_prompt_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty system prompt"):
            Variant("bad", "   ")

    def test_shadow_with_share_rejected(self) -> None:
        with pytest.raises(ValueError, match="share 0"):
            Variant("bad", "x", share=0.1, shadow=True)


class TestShadow:
    def test_shadow_never_serves(self) -> None:
        registry = _registry(Variant("live", "x", share=0.5), Variant("next", "y", shadow=True))
        for session in range(1, 5_000):
            assert registry.resolve(session).serving_id in {"base", "live"}

    def test_shadow_runs_only_on_leftover_traffic(self) -> None:
        """A shadow call is always an extra call: it never overlaps a
        bucket that an experiment is already serving."""
        registry = _registry(Variant("live", "x", share=0.5), Variant("next", "y", shadow=True))
        shadowed = 0
        for session in range(1, 5_000):
            assignment = registry.resolve(session)
            if assignment.shadow is not None:
                shadowed += 1
                assert assignment.serving_id == "base"  # leftover is default's
        # The leftover half is shadowed in its entirety (one shadow variant).
        assert abs(shadowed / 5_000 - 0.5) < 0.03

    def test_no_shadow_when_experiments_fill_all_traffic(self) -> None:
        registry = _registry(Variant("live", "x", share=1.0), Variant("next", "y", shadow=True))
        assert all(registry.resolve(s).shadow is None for s in range(1, 2_000))

    def test_multiple_shadows_split_the_leftover(self) -> None:
        registry = _registry(
            Variant("live", "x", share=0.4),
            Variant("s1", "y", shadow=True),
            Variant("s2", "z", shadow=True),
        )
        seen: set[str] = set()
        for session in range(1, 5_000):
            shadow = registry.resolve(session).shadow
            if shadow is not None:
                seen.add(shadow.id)
        assert seen == {"s1", "s2"}


class TestFromFile:
    def _write(self, tmp_path: Path, payload: object) -> str:
        file = tmp_path / "variants.json"
        file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return str(file)

    def test_loads_experiments(self, tmp_path: Path) -> None:
        path = self._write(
            tmp_path,
            {"experiments": [{"id": "terser", "system_prompt": "简短。", "share": 0.3}]},
        )
        registry = VariantRegistry.from_file(path, DEFAULT)
        assert [v.id for v in registry.variants] == ["base", "terser"]

    def test_missing_file_is_default_only(self, tmp_path: Path) -> None:
        registry = VariantRegistry.from_file(tmp_path / "nope.json", DEFAULT)
        assert registry.variants == (DEFAULT,)

    def test_unreadable_file_is_default_only(self, tmp_path: Path) -> None:
        file = tmp_path / "broken.json"
        file.write_text("{not json", encoding="utf-8")
        registry = VariantRegistry.from_file(file, DEFAULT)
        assert registry.variants == (DEFAULT,)

    def test_malformed_entry_skipped_others_kept(self, tmp_path: Path) -> None:
        path = self._write(
            tmp_path,
            {
                "experiments": [
                    {"id": "ok", "system_prompt": "fine", "share": 0.2},
                    {"id": "no-prompt", "share": 0.2},
                    "not-a-dict",
                ]
            },
        )
        registry = VariantRegistry.from_file(path, DEFAULT)
        assert [v.id for v in registry.variants] == ["base", "ok"]

    def test_default_always_comes_from_code(self, tmp_path: Path) -> None:
        """A file can never replace the default: a broken experiment cannot
        take the product down."""
        path = self._write(
            tmp_path,
            {"experiments": [{"id": "x", "system_prompt": "p", "share": 2.0}]},
        )
        registry = VariantRegistry.from_file(path, DEFAULT)
        assert registry.default is DEFAULT
        assert registry.variants == (DEFAULT,)


class TestShadowLog:
    def test_bounded_ring_keeps_newest(self) -> None:
        log = ShadowLog(capacity=3)
        for index in range(5):
            log.add(ShadowRecord("v", index, 10, 20))
        assert [record["session_id"] for record in log.snapshot()] == [2, 3, 4]

    def test_counts_by_variant(self) -> None:
        log = ShadowLog()
        log.add(ShadowRecord("a", 1, 1, 1))
        log.add(ShadowRecord("b", 2, 1, 1))
        log.add(ShadowRecord("a", 3, 1, 1))
        assert log.counts() == {"a": 2, "b": 1}

    def test_records_carry_sizes_never_text(self) -> None:
        record = ShadowRecord("a", 1, 12, 34).as_dict()
        assert set(record) == {"variant", "session_id", "prompt_chars", "response_chars"}


# ---------------------------------------------------------------------------
# Integration: variant assignment reaches generation on the real compiled graph
# ---------------------------------------------------------------------------


class _PersonaCaptureLLM:
    """Records the system prompt of every generate() call; answers plainly.

    Mirrors the LLMServiceBase surface the graph uses (generate, stream,
    token helpers). Records prompts so a test can see WHICH persona a
    session was served, and how many calls a turn made.
    """

    def __init__(self, reply: str = "好的。") -> None:
        self.api_key = "test"
        self.model = "fake"
        self.reply = reply
        self.personas: list[str] = []

    async def generate(
        self,
        messages: list[Any],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> Any:
        self.personas.append(messages[0].content)
        from app.services.llm.base import LLMResponse

        return LLMResponse(content=self.reply, model=self.model)

    async def generate_stream(self, messages: list[Any], *args: Any, **kwargs: Any):
        self.personas.append(messages[0].content)
        yield self.reply

    def estimate_tokens(self, text: str) -> int:
        return len(text)

    async def count_tokens(self, messages: list[Any]) -> int:
        return 0


def _graph_with_registry(
    llm: _PersonaCaptureLLM, registry: VariantRegistry | None
) -> tuple[Any, Any]:
    from types import SimpleNamespace

    from langgraph.checkpoint.memory import MemorySaver

    from app.services.chat.chat_service import ChatService
    from app.services.dialogue.graph import build_dialogue_graph
    from app.services.dialogue.tools import create_default_tool_registry
    from app.services.evaluation.routing_eval import (
        _EVAL_CORPUS,
        _HashedBagEmbeddings,
        _LexicalHybridSearch,
    )
    from app.services.faq.store import create_faq_service
    from app.services.guardrails.base import GuardrailService
    from app.services.guardrails.input_guard import DefaultInputGuardrail
    from app.services.intent.rule_based import RuleBasedIntentDetector

    graph = build_dialogue_graph(
        intent_detector=RuleBasedIntentDetector(),
        slot_filler=None,
        tool_registry=create_default_tool_registry(),
        # This suite exercises the generation persona. Use independent document
        # IDs so a synthetic demo FAQ cannot satisfy a visitor turn before generation.
        retrieval_pipeline={
            "hybrid_search": _LexicalHybridSearch(
                [{**doc, "id": "variant-test-" + doc["id"]} for doc in _EVAL_CORPUS]
            )
        },
        llm_service=llm,  # type: ignore[arg-type]
        guardrail_service=GuardrailService(input_guard=DefaultInputGuardrail()),
        checkpointer=MemorySaver(),
        faq_service=create_faq_service(_HashedBagEmbeddings()),
        variant_registry=registry,
    )
    return ChatService(graph=graph), SimpleNamespace(nodes=graph)


class TestVariantIntegration:
    """A RAG question per session; read which persona generated the reply."""

    QUESTION = "退换货有什么规定"  # reaches RAG generation (not the FAQ fast path)

    @pytest.mark.parametrize("stream", [False, True])
    async def test_guest_boundary_after_variant_selection_does_not_affect_private(
        self, stream: bool
    ) -> None:
        registry = _registry(Variant("exp", "你是实验客服。", share=1.0))
        llm = _PersonaCaptureLLM()
        chat, _ = _graph_with_registry(llm, registry)
        if stream:
            async for _ in chat.process_message_stream(1, self.QUESTION, 1, guest_support=True):
                pass
        else:
            await chat.process_message(1, self.QUESTION, 1, guest_support=True)
        await chat.process_message(2, self.QUESTION, 2)
        assert llm.personas[0].startswith("你是实验客服。")
        assert "不要主动推荐" in llm.personas[0]
        assert "价格提醒" not in llm.personas[1]

    async def test_guest_boundary_follows_custom_persona(self) -> None:
        from unittest.mock import Mock

        from app.services.dialogue.nodes import NodeFactory

        llm = _PersonaCaptureLLM()
        node = NodeFactory(
            intent_detector=Mock(),
            slot_filler=None,
            tool_registry=Mock(),
            llm_service=Mock(generate=llm.generate),
            system_prompt="自定义客服",
        )
        await node._call_llm("你好", {"configurable": {"guest_support": True}})
        assert llm.personas[0].startswith("自定义客服")
        assert "不要主动推荐" in llm.personas[0]

    async def _persona_for_session(self, registry: VariantRegistry | None, session: int) -> str:
        llm = _PersonaCaptureLLM()
        chat, _ = _graph_with_registry(llm, registry)
        await chat.process_message(session, self.QUESTION, 1)
        assert llm.personas, "no generation happened for this session"
        return llm.personas[0]

    async def test_no_registry_serves_builtin_persona(self) -> None:
        persona = await self._persona_for_session(None, 1)
        assert "Agent Store" in persona  # the built-in CS persona

    async def test_full_rollout_serves_the_experiment_persona(self) -> None:
        registry = _registry(Variant("exp", "你是实验客服。", share=1.0))
        persona = await self._persona_for_session(registry, 1)
        assert persona.startswith("你是实验客服。")

    async def test_assignment_is_stable_across_turns_of_one_session(self) -> None:
        registry = _registry(Variant("exp", "你是实验客服。", share=0.5))
        llm = _PersonaCaptureLLM()
        chat, _ = _graph_with_registry(llm, registry)
        for _ in range(3):
            await chat.process_message(7, self.QUESTION, 1)
        first = llm.personas[0]
        assert all(p == first for p in llm.personas)

    async def test_split_reaches_both_arms(self) -> None:
        registry = _registry(Variant("exp", "你是实验客服。", share=0.5))
        served = {await self._persona_for_session(registry, s) for s in range(1, 25)}
        # The registry's default variant is the test's own DEFAULT persona.
        assert any(p.startswith("你是实验客服。") for p in served)
        assert any(p == DEFAULT.system_prompt for p in served)

    async def test_experiment_answer_is_marked_uncacheable(self) -> None:
        """An experiment arm's reply must never enter a cross-session cache,
        or arm B would be served arm A's cached answer.

        Pinned on the mechanism the cache layer reads: the per-request
        configurable carries shared_cache_blocked + the arm's id for an
        experiment session, and carries neither for the default arm.
        """
        from app.services.dialogue.nodes import NodeFactory

        seen: dict[str, dict[str, Any]] = {}

        original = NodeFactory._call_llm

        async def spy(self: Any, user_content: str, config: Any = None, *a: Any, **k: Any):
            response = await original(self, user_content, config, *a, **k)
            if config is not None:
                seen["configurable"] = dict(config.get("configurable") or {})
            return response

        NodeFactory._call_llm = spy  # type: ignore[method-assign]
        try:
            registry = _registry(Variant("exp", "你是实验客服。", share=1.0))
            await self._persona_for_session(registry, 1)
            experiment = seen.get("configurable", {})
            assert experiment.get("shared_cache_blocked") is True
            assert experiment.get("prompt_variant") == "exp"

            seen.clear()
            await self._persona_for_session(None, 1)
            default = seen.get("configurable", {})
            assert default.get("shared_cache_blocked") is not True
            assert "prompt_variant" not in default
        finally:
            NodeFactory._call_llm = original  # type: ignore[method-assign]

    async def test_shadow_runs_as_an_extra_call_and_is_not_served(self) -> None:
        registry = _registry(
            Variant("live", "你是线上实验。", share=0.5), Variant("next", "你是影子。", shadow=True)
        )
        served_personas: set[str] = set()
        shadow_calls = 0
        for session in range(1, 60):
            llm = _PersonaCaptureLLM()
            chat, _ = _graph_with_registry(llm, registry)
            await chat.process_message(session, self.QUESTION, 1)
            served_personas.add(llm.personas[0])
            shadow_calls += sum(1 for p in llm.personas if p.startswith("你是影子。"))
        assert all(not p.startswith("你是影子。") for p in served_personas)
        assert shadow_calls > 0  # the shadow variant did run, as extra calls

    async def test_shadow_call_count_exceeds_serving_calls(self) -> None:
        """Where a shadow fires the turn makes TWO generate calls: the
        serving one and the shadow one. The reply is still the serving
        variant's."""
        registry = _registry(Variant("next", "你是影子。", shadow=True))
        for session in range(1, 40):
            llm = _PersonaCaptureLLM()
            chat, _ = _graph_with_registry(llm, registry)
            await chat.process_message(session, self.QUESTION, 1)
            if len(llm.personas) == 2:
                assert llm.personas[0].startswith("你是客服") or "Agent Store" in llm.personas[0]
                assert llm.personas[1].startswith("你是影子。")
                return
        raise AssertionError("shadow never fired across 40 sessions")
