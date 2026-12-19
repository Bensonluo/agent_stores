"""
Hybrid intent detector: the rules → vector-recall → LLM funnel.

Layer 1 (rules) short-circuits confident shop-scope traffic for free;
layer 2 (exemplar recall, optional) resolves colloquial rewrites the
rule keywords miss without an LLM call; layer 3 (LLM) takes the
residual long tail. Every terminal path carries its layer in metadata
(``method``) and in the ``intent_layer_total`` counter, so the funnel
distribution is observable and the LLM share can be alerted on.
"""

import json
import logging
import time
from typing import Any

from app.config.settings import settings
from app.core.exceptions import ExternalServiceError
from app.models.enums.intent import Intent
from app.services.intent.base import (
    IntentDetection,
    IntentDetector,
    IntentResult,
)
from app.services.intent.llm_based import LLMIntentDetector
from app.services.intent.metrics import INTENT_LAYER_TOTAL
from app.services.intent.rule_based import RuleBasedIntentDetector

logger = logging.getLogger(__name__)


def _log_intent_sample(
    query: str,
    layer: str,
    intent: Intent,
    confidence: float,
    rule_intent: Intent | None,
    co_intents: list[Intent] | None = None,
    fallback: str | None = None,
) -> None:
    """Append one terminal verdict to the JSONL distillation sink (best effort).

    Feeds later small-model training with real-traffic (utterance,
    label) pairs. Off by default; any I/O failure is swallowed — the
    sample log must never affect a dialogue turn.
    """
    path = settings.INTENT_SAMPLE_LOG_FILE
    if not path:
        return
    try:
        record = {
            "ts": time.time(),
            "query": query[:200],
            "layer": layer,
            "intent": intent.value,
            "confidence": round(confidence, 4),
            "rule_intent": rule_intent.value if rule_intent is not None else None,
        }
        if co_intents:
            record["co_intents"] = [intent.value for intent in co_intents]
        if fallback:
            record["fallback"] = fallback
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        logger.debug("Intent sample log write failed", exc_info=True)


class HybridIntentDetector(IntentDetector):
    """
    Hybrid intent detector combining rule-based, exemplar-recall and LLM layers.

    Strategy:
    1. Try rule-based detection first (fast, cheap)
    2. If confidence is below threshold, try exemplar recall (optional,
       one embed call — no LLM cost)
    3. Fall back to the LLM for the residual long tail
    4. Balance between speed and accuracy
    """

    def __init__(
        self,
        rule_based: RuleBasedIntentDetector,
        llm_based: LLMIntentDetector,
        confidence_threshold: float = 0.7,
        exemplar_store: Any | None = None,
    ) -> None:
        """
        Initialize the hybrid intent detector.

        Args:
            rule_based: Rule-based detector instance
            llm_based: LLM-based detector instance
            confidence_threshold: Threshold for using deeper layers (0.0-1.0)
            exemplar_store: Optional intent exemplar recall store (layer 2).
                None keeps the legacy rules → LLM funnel unchanged.
        """
        self.rule_based = rule_based
        self.llm_based = llm_based
        self.confidence_threshold = confidence_threshold
        self.exemplar_store = exemplar_store

    async def detect(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> Intent:
        """
        Detect intent using hybrid approach.

        Args:
            query: User's text query
            context: Optional context

        Returns:
            Intent: Detected intent category
        """
        result = await self.detect_with_confidence(query, context)
        return result.intent

    async def detect_with_confidence(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> IntentResult:
        """
        Detect intent with confidence using hybrid approach.

        Args:
            query: User's text query
            context: Optional context

        Returns:
            IntentResult: Detected intent with confidence and metadata
        """
        # Layer 1: rule-based (free)
        rule_result = await self.rule_based.detect_with_confidence(query, context)

        # Use rule-based result if confidence is high enough
        if rule_result.confidence >= self.confidence_threshold:
            INTENT_LAYER_TOTAL.labels(layer="rule_based").inc()
            _log_intent_sample(
                query, "rule_based", rule_result.intent, rule_result.confidence, None
            )
            return IntentResult(
                intent=rule_result.intent,
                confidence=rule_result.confidence,
                metadata={
                    "method": "rule_based",
                    "threshold": self.confidence_threshold,
                    **(rule_result.metadata or {}),
                },
            )

        # Layer 2: exemplar recall (one embed call, no LLM). Any failure
        # or miss below keeps the funnel behavior identical to before.
        recall = await self._try_exemplar_recall(query)
        if recall is not None:
            INTENT_LAYER_TOTAL.labels(layer="vector_recall").inc()
            _log_intent_sample(
                query, "vector_recall", recall.intent, recall.confidence, rule_result.intent
            )
            return IntentResult(
                intent=recall.intent,
                confidence=recall.confidence,
                metadata={
                    "method": "vector_recall",
                    "threshold": self.confidence_threshold,
                    "rule_intent": rule_result.intent.value,
                    **(recall.metadata or {}),
                },
            )

        # Layer 3: LLM for the residual long tail. Light-tier providers are
        # deliberately outside the resilient chain; an outage/empty reasoning
        # response must degrade to the deterministic rule signal, never fail
        # the whole dialogue turn.
        try:
            llm_result = await self.llm_based.detect_with_confidence(query, context)
        except ExternalServiceError:
            INTENT_LAYER_TOTAL.labels(layer="rule_fallback").inc()
            _log_intent_sample(
                query,
                "rule_fallback",
                rule_result.intent,
                rule_result.confidence,
                rule_result.intent,
            )
            return IntentResult(
                intent=rule_result.intent,
                confidence=rule_result.confidence,
                metadata={
                    "method": "rule_based",
                    "fallback": "llm_unavailable",
                    "threshold": self.confidence_threshold,
                    "rule_intent": rule_result.intent.value,
                    **(rule_result.metadata or {}),
                },
            )

        # The LLM fallback is an upgrade attempt, not a blind override.
        # When it comes back weaker than the rule layer (e.g. a reasoning
        # model truncated its content to '' → unknown/0.0), keep the rule
        # result rather than discarding the rule signal entirely.
        if llm_result.confidence < rule_result.confidence:
            INTENT_LAYER_TOTAL.labels(layer="rule_fallback").inc()
            _log_intent_sample(
                query,
                "rule_fallback",
                rule_result.intent,
                rule_result.confidence,
                rule_result.intent,
            )
            return IntentResult(
                intent=rule_result.intent,
                confidence=rule_result.confidence,
                metadata={
                    "method": "rule_based",
                    "fallback": "llm_below_rule_confidence",
                    "threshold": self.confidence_threshold,
                    "rule_intent": rule_result.intent.value,
                    "llm_intent": llm_result.intent.value,
                    "llm_confidence": llm_result.confidence,
                    **(rule_result.metadata or {}),
                },
            )

        INTENT_LAYER_TOTAL.labels(layer="llm_fallback").inc()
        _log_intent_sample(
            query, "llm_fallback", llm_result.intent, llm_result.confidence, rule_result.intent
        )
        return IntentResult(
            intent=llm_result.intent,
            confidence=llm_result.confidence,
            metadata={
                "method": "llm_fallback",
                "rule_confidence": rule_result.confidence,
                "threshold": self.confidence_threshold,
                "rule_intent": rule_result.intent.value,
                **(llm_result.metadata or {}),
            },
        )

    async def _try_exemplar_recall(self, query: str) -> IntentResult | None:
        """Layer 2 attempt; any failure means "no verdict" — never a chat error."""
        if self.exemplar_store is None:
            return None
        try:
            # isinstance narrows the store protocol (kept Any for DI) and
            # rejects a misbehaving store's non-IntentResult payload.
            recall = await self.exemplar_store.match(query)
            return recall if isinstance(recall, IntentResult) else None
        except Exception:  # noqa: BLE001 - optimization layer must not fail turns
            logger.debug("Exemplar recall failed; falling through to the LLM leg", exc_info=True)
            return None

    async def detect_multi(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> IntentDetection:
        """Arbitrate complete request-scoped verdicts, then record the verdict.

        Every terminal branch lands in the intent sample log with its
        method and co-detected intents, so the log can serve as a
        multi-request evaluation set.
        """
        detection = await self._detect_multi(query, context)
        metadata = detection.primary.metadata or {}
        rule_intent = metadata.get("rule_intent")
        _log_intent_sample(
            query,
            str(metadata.get("method", "rule_based")),
            detection.primary.intent,
            detection.primary.confidence,
            Intent(rule_intent) if isinstance(rule_intent, str) else None,
            co_intents=[item.intent for item in detection.co_detected],
            fallback=metadata.get("fallback"),
        )
        return detection

    async def _detect_multi(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> IntentDetection:
        """Arbitrate complete request-scoped verdicts, never union lexical labels.

        A strong primary does not short-circuit a plausibly mixed message.
        Exemplar recall runs only for single-request-shaped messages —
        span splitting, speech-act classification and admission all stay
        in the deterministic layers. On invalid output or service outage,
        retain the conservative rule verdict, including its original
        request spans.
        """
        from app.services.intent.multi_intent import plausible_mixed_request

        rules = await self.rule_based.detect_multi(query, context)

        def annotate(detection: IntentDetection, **metadata: Any) -> IntentDetection:
            primary = detection.primary
            return IntentDetection(
                primary=IntentResult(
                    primary.intent, primary.confidence, {**(primary.metadata or {}), **metadata}
                ),
                primary_query=detection.primary_query,
                speech_act=detection.speech_act,
                entity_index=detection.entity_index,
                co_detected=detection.co_detected,
            )

        if rules.primary.confidence >= self.confidence_threshold and not plausible_mixed_request(
            query
        ):
            INTENT_LAYER_TOTAL.labels(layer="rule_based").inc()
            return annotate(
                rules,
                method="rule_based",
                threshold=self.confidence_threshold,
                rule_intent=rules.primary.intent.value,
            )

        # Layer 2 for multi: recall never overrides span structure. A
        # plausibly mixed message or a message the rules already split
        # into requests goes straight to the LLM leg as before.
        recall: IntentResult | None = None
        if not plausible_mixed_request(query) and not rules.co_detected:
            try:
                if self.exemplar_store is not None:
                    recall = await self.exemplar_store.match(query)
            except Exception:  # noqa: BLE001 - optimization layer must not fail turns
                logger.debug(
                    "Exemplar recall failed; falling through to the LLM leg", exc_info=True
                )
                recall = None
        if recall is not None:
            INTENT_LAYER_TOTAL.labels(layer="vector_recall").inc()
            return IntentDetection(
                primary=IntentResult(
                    recall.intent,
                    recall.confidence,
                    {
                        "method": "vector_recall",
                        "threshold": self.confidence_threshold,
                        "rule_intent": rules.primary.intent.value,
                        **(recall.metadata or {}),
                    },
                ),
                primary_query=rules.primary_query,
                speech_act=rules.speech_act,
                entity_index=rules.entity_index,
                co_detected=[],
            )

        try:
            llm = await self.llm_based.detect_multi(query, context)
        except ExternalServiceError:
            INTENT_LAYER_TOTAL.labels(layer="rule_fallback").inc()
            return annotate(
                rules,
                method="rule_based",
                fallback="llm_unavailable",
                rule_intent=rules.primary.intent.value,
            )

        if (llm.primary.metadata or {}).get("invalid_response"):
            INTENT_LAYER_TOTAL.labels(layer="rule_fallback").inc()
            return annotate(
                rules,
                method="rule_based",
                fallback="llm_invalid_response",
                rule_intent=rules.primary.intent.value,
            )
        mixed_upgrade = (
            plausible_mixed_request(query)
            and bool(llm.co_detected)
            and llm.primary.confidence >= self.confidence_threshold
        )
        if llm.primary.confidence < rules.primary.confidence and not mixed_upgrade:
            INTENT_LAYER_TOTAL.labels(layer="rule_fallback").inc()
            return annotate(
                rules,
                method="rule_based",
                fallback="llm_below_rule_confidence",
                rule_intent=rules.primary.intent.value,
            )
        INTENT_LAYER_TOTAL.labels(layer="llm_fallback").inc()
        return annotate(
            llm,
            method="llm_fallback",
            rule_confidence=rules.primary.confidence,
            rule_intent=rules.primary.intent.value,
        )
