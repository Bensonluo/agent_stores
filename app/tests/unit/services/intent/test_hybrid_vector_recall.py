"""Hybrid funnel arbitration tests: rules → vector recall → LLM.

Duck-typed fakes for all three layers (no model, no network). Pins the
layer contract: recall runs only after a weak rule verdict, never on
mixed-message or pre-split shapes, and any store failure degrades to
the legacy funnel. The no-store constructor must behave byte-identically
to the pre-recall detector.
"""

from typing import Any
from unittest.mock import Mock

import pytest
from prometheus_client import REGISTRY

from app.core.exceptions import ExternalServiceError
from app.models.enums.intent import Intent
from app.services.intent.base import (
    CoDetectedIntent,
    IntentDetection,
    IntentResult,
)
from app.services.intent.hybrid import HybridIntentDetector
from app.services.intent.llm_based import LLMIntentDetector
from app.services.intent.rule_based import RuleBasedIntentDetector
from app.services.llm.base import LLMServiceBase


class FakeRuleDetector(RuleBasedIntentDetector):
    """Configurable rule layer; records detect_multi calls."""

    def __init__(
        self,
        result: IntentResult | None = None,
        multi: IntentDetection | None = None,
    ) -> None:
        super().__init__()
        self.result = result or IntentResult(Intent.UNKNOWN, 0.2)
        self.multi = multi
        self.multi_calls = 0

    async def detect(self, query: str, context: dict[str, Any] | None = None) -> Intent:
        return (await self.detect_with_confidence(query, context)).intent

    async def detect_with_confidence(
        self, query: str, context: dict[str, Any] | None = None
    ) -> IntentResult:
        return self.result

    async def detect_multi(
        self, query: str, context: dict[str, Any] | None = None
    ) -> IntentDetection:
        self.multi_calls += 1
        if self.multi is not None:
            return self.multi
        return IntentDetection(primary=self.result)


class FakeLLMDetector(LLMIntentDetector):
    """Configurable LLM layer; raises on demand; records calls."""

    def __init__(
        self,
        result: IntentResult | None = None,
        multi: IntentDetection | None = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__(llm_service=Mock(spec=LLMServiceBase))
        self.result = result or IntentResult(Intent.CHITCHAT, 0.9)
        self.multi = multi
        self.error = error
        self.calls = 0
        self.multi_calls = 0

    async def detect(self, query: str, context: dict[str, Any] | None = None) -> Intent:
        return (await self.detect_with_confidence(query, context)).intent

    async def detect_with_confidence(
        self, query: str, context: dict[str, Any] | None = None
    ) -> IntentResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result

    async def detect_multi(
        self, query: str, context: dict[str, Any] | None = None
    ) -> IntentDetection:
        self.multi_calls += 1
        if self.error is not None:
            raise self.error
        if self.multi is not None:
            return self.multi
        return IntentDetection(primary=self.result)


class FakeExemplarStore:
    """Preset match() outcome with call recording."""

    def __init__(self, outcome: IntentResult | None = None, error: Exception | None = None) -> None:
        self.outcome = outcome
        self.error = error
        self.calls: list[str] = []

    async def match(self, query: str) -> IntentResult | None:
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        return self.outcome


RECALL_HIT = IntentResult(
    Intent.REFUND,
    0.91,
    {"method": "vector_recall", "score": 0.91, "runner_up_score": 0.4},
)


def _layer_value(layer: str) -> float:
    value = REGISTRY.get_sample_value("intent_layer_total", {"layer": layer})
    return value or 0.0


def _detector(
    rule: FakeRuleDetector,
    llm: FakeLLMDetector,
    store: FakeExemplarStore | None = None,
) -> HybridIntentDetector:
    return HybridIntentDetector(
        rule_based=rule,
        llm_based=llm,
        confidence_threshold=0.7,
        exemplar_store=store,
    )


# ---------------------------------------------------------------------------
# Single-intent funnel
# ---------------------------------------------------------------------------


async def test_confident_rule_short_circuits_without_recall_or_llm() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.REFUND, 0.9))
    llm = FakeLLMDetector()
    store = FakeExemplarStore(RECALL_HIT)
    result = await _detector(rule, llm, store).detect_with_confidence("我要退款")
    assert result.intent is Intent.REFUND
    assert (result.metadata or {})["method"] == "rule_based"
    assert store.calls == [] and llm.calls == 0


async def test_weak_rule_plus_recall_hit_returns_recall_without_llm() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.2))
    llm = FakeLLMDetector()
    store = FakeExemplarStore(RECALL_HIT)
    result = await _detector(rule, llm, store).detect_with_confidence("把钱要回来")
    assert result.intent is Intent.REFUND
    assert (result.metadata or {})["method"] == "vector_recall"
    assert (result.metadata or {})["rule_intent"] == "unknown"
    assert llm.calls == 0
    assert store.calls == ["把钱要回来"]


async def test_weak_rule_plus_recall_miss_falls_to_llm() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.2))
    llm = FakeLLMDetector(IntentResult(Intent.CHITCHAT, 0.9))
    store = FakeExemplarStore(None)
    result = await _detector(rule, llm, store).detect_with_confidence("随便说说")
    assert result.intent is Intent.CHITCHAT
    assert (result.metadata or {})["method"] == "llm_fallback"
    assert llm.calls == 1


async def test_store_exception_degrades_to_llm_leg() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.2))
    llm = FakeLLMDetector(IntentResult(Intent.CHITCHAT, 0.9))
    store = FakeExemplarStore(None, error=RuntimeError("embedder exploded"))
    result = await _detector(rule, llm, store).detect_with_confidence("随便说说")
    assert result.intent is Intent.CHITCHAT
    assert (result.metadata or {})["method"] == "llm_fallback"


async def test_llm_outage_still_keeps_rule_verdict() -> None:
    from app.core.exceptions import ExternalServiceError

    rule = FakeRuleDetector(IntentResult(Intent.RETURN, 0.4))
    llm = FakeLLMDetector(error=ExternalServiceError("light tier down"))
    store = FakeExemplarStore(None)
    result = await _detector(rule, llm, store).detect_with_confidence("帮我退个货")
    assert result.intent is Intent.RETURN
    assert (result.metadata or {})["fallback"] == "llm_unavailable"


async def test_layer_counter_ticks_vector_recall() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.2))
    llm = FakeLLMDetector()
    store = FakeExemplarStore(RECALL_HIT)
    before = _layer_value("vector_recall")
    await _detector(rule, llm, store).detect_with_confidence("把钱要回来")
    assert _layer_value("vector_recall") == pytest.approx(before + 1)


# ---------------------------------------------------------------------------
# Backward compatibility: no store wired → legacy behavior byte-identical
# ---------------------------------------------------------------------------


async def test_no_store_legacy_funnel_unchanged() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.2))
    llm = FakeLLMDetector(IntentResult(Intent.CHITCHAT, 0.9))
    result = await _detector(rule, llm, None).detect_with_confidence("随便说说")
    assert result.intent is Intent.CHITCHAT
    assert (result.metadata or {})["method"] == "llm_fallback"


async def test_legacy_llm_below_rule_confidence_keeps_rule() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.RETURN, 0.4))
    llm = FakeLLMDetector(IntentResult(Intent.UNKNOWN, 0.1))
    result = await _detector(rule, llm, None).detect_with_confidence("退一下这个货")
    assert result.intent is Intent.RETURN
    assert (result.metadata or {})["fallback"] == "llm_below_rule_confidence"


# ---------------------------------------------------------------------------
# Multi-intent funnel (detect_multi)
# ---------------------------------------------------------------------------


async def test_multi_rule_confident_single_span_skips_recall() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.REFUND, 0.9))
    llm = FakeLLMDetector()
    store = FakeExemplarStore(RECALL_HIT)
    detection = await _detector(rule, llm, store).detect_multi("我要退款")
    assert detection.primary.intent is Intent.REFUND
    assert (detection.primary.metadata or {})["method"] == "rule_based"
    assert store.calls == [] and llm.multi_calls == 0


async def test_multi_mixed_message_skips_recall_goes_llm() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.2))
    llm = FakeLLMDetector(
        multi=IntentDetection(
            primary=IntentResult(Intent.REFUND, 0.9),
            co_detected=[CoDetectedIntent(intent=Intent.QUERY_ORDER, query="查一下ORD1001")],
        )
    )
    store = FakeExemplarStore(RECALL_HIT)
    detection = await _detector(rule, llm, store).detect_multi("查一下ORD1001，退款ORD1002")
    assert detection.primary.intent is Intent.REFUND
    assert len(detection.co_detected) == 1
    assert store.calls == []  # mixed shape: recall must not run
    assert llm.multi_calls == 1


async def test_multi_pre_split_by_rules_skips_recall() -> None:
    rule = FakeRuleDetector(
        IntentResult(Intent.UNKNOWN, 0.2),
        multi=IntentDetection(
            primary=IntentResult(Intent.REFUND, 0.5),
            co_detected=[CoDetectedIntent(intent=Intent.RETURN, query="退货", confidence=0.5)],
        ),
    )
    llm = FakeLLMDetector(multi=IntentDetection(primary=IntentResult(Intent.CHITCHAT, 0.9)))
    store = FakeExemplarStore(RECALL_HIT)
    detection = await _detector(rule, llm, store).detect_multi("退款，退货")
    assert store.calls == []  # rules already produced spans; recall never overrides them
    # The stronger LLM verdict wins as in the legacy funnel — the pinned
    # contract is only that recall neither ran nor clobbered the spans.
    assert (detection.primary.metadata or {})["method"] == "llm_fallback"


async def test_multi_single_span_recall_hit_preserves_rule_frame() -> None:
    rule = FakeRuleDetector(
        IntentResult(Intent.UNKNOWN, 0.2),
        multi=IntentDetection(
            primary=IntentResult(Intent.UNKNOWN, 0.2),
            speech_act="informational",
            entity_index=3,
            primary_query="退货咋整",
        ),
    )
    llm = FakeLLMDetector()
    store = FakeExemplarStore(RECALL_HIT)
    detection = await _detector(rule, llm, store).detect_multi("退货咋整")
    assert detection.primary.intent is Intent.REFUND
    assert (detection.primary.metadata or {})["method"] == "vector_recall"
    assert detection.speech_act == "informational"
    assert detection.entity_index == 3
    assert detection.primary_query == "退货咋整"
    assert detection.co_detected == []
    assert llm.multi_calls == 0


async def test_multi_recall_miss_falls_to_llm() -> None:
    rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.2))
    llm = FakeLLMDetector(multi=IntentDetection(primary=IntentResult(Intent.CHITCHAT, 0.9)))
    store = FakeExemplarStore(None)
    detection = await _detector(rule, llm, store).detect_multi("随便聊聊")
    assert detection.primary.intent is Intent.CHITCHAT
    assert (detection.primary.metadata or {})["method"] == "llm_fallback"
    assert store.calls == ["随便聊聊"]


class TestNegationVetoOnRecall:
    """A negated query must never get a vector-recall verdict: embeddings
    cannot see negation ('不退款' ≈ '退款' in vector space), so the store
    refuses negated requests and the turn falls to the LLM leg, whose
    verdict the admission layer's negation rules then police."""

    async def test_negated_message_does_not_get_vector_recall_verdict(self):
        from app.services.dialogue.variants import (
            Variant,  # noqa: F401  (unused; keeps import block stable)
        )
        from app.services.intent.exemplar_store import IntentExemplarStore
        from app.services.intent.hybrid import HybridIntentDetector

        class _ConstantEmbedder:
            api_key = "test"
            model = "constant"

            async def embed(self, texts):
                from app.services.embeddings.base import EmbeddingResult

                return EmbeddingResult(
                    embeddings=[[1.0, 0.0, 0.0]] * len(texts),
                    model="constant",
                    dimensions=3,
                    tokens_used=0,
                )

        from app.services.intent.exemplar_store import IntentExemplar

        entries = [
            IntentExemplar(label="refund", texts=["退款", "我要退款"]),
            IntentExemplar(label="query_order", texts=["查订单"]),
        ]
        store = IntentExemplarStore(_ConstantEmbedder(), entries)
        rule = FakeRuleDetector(IntentResult(Intent.UNKNOWN, 0.0))
        llm = FakeLLMDetector(IntentResult(Intent.CHITCHAT, 0.9))
        detector = HybridIntentDetector(rule_based=rule, llm_based=llm, exemplar_store=store)
        result = await detector.detect_with_confidence("我不打算退款了")
        # The vector layer must not have produced a verdict for a negated query.
        assert (result.metadata or {}).get("method") != "vector_recall"


# ---------------------------------------------------------------------------
# Intent sample log: every terminal branch of detect_multi is recorded
# ---------------------------------------------------------------------------


def _enable_sample_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    import json

    from app.config.settings import settings

    path = tmp_path / "intent_samples.jsonl"
    monkeypatch.setattr(settings, "INTENT_SAMPLE_LOG_FILE", str(path))

    def read() -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    return read


async def test_multi_sample_log_records_co_intents_on_llm_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    read = _enable_sample_log(monkeypatch, tmp_path)
    llm = FakeLLMDetector(
        multi=IntentDetection(
            primary=IntentResult(Intent.QUERY_ORDER, 0.9),
            co_detected=[CoDetectedIntent(intent=Intent.REFUND, query="另外退款")],
        )
    )
    await _detector(FakeRuleDetector(), llm).detect_multi("订单到哪了？另外盯着帐篷")
    records = read()
    assert len(records) == 1
    assert records[0]["layer"] == "llm_fallback"
    assert records[0]["intent"] == Intent.QUERY_ORDER.value
    assert records[0]["co_intents"] == [Intent.REFUND.value]


async def test_multi_sample_log_records_rule_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    read = _enable_sample_log(monkeypatch, tmp_path)
    llm = FakeLLMDetector(error=ExternalServiceError("down"))
    await _detector(FakeRuleDetector(IntentResult(Intent.REFUND, 0.4)), llm).detect_multi(
        "退款咋弄"
    )
    records = read()
    assert len(records) == 1
    assert records[0]["layer"] == "rule_based"
    assert records[0]["fallback"] == "llm_unavailable"
    assert records[0]["intent"] == Intent.REFUND.value
    assert "co_intents" not in records[0]


async def test_multi_sample_log_rule_confident_and_single_recall_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    read = _enable_sample_log(monkeypatch, tmp_path)
    await _detector(
        FakeRuleDetector(IntentResult(Intent.REFUND, 0.9)), FakeLLMDetector()
    ).detect_multi("我要退款")
    await _detector(
        FakeRuleDetector(), FakeLLMDetector(), FakeExemplarStore(RECALL_HIT)
    ).detect_multi("退货咋整")
    assert [record["layer"] for record in read()] == ["rule_based", "vector_recall"]
