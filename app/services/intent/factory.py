"""
Factory for creating intent detector instances.

Provides simple interface for creating intent detectors with proper configuration.
"""

from typing import Any

from app.config.settings import settings
from app.services.intent.base import IntentDetector
from app.services.intent.llm_based import LLMIntentDetector
from app.services.intent.rule_based import RuleBasedIntentDetector
from app.services.llm.base import LLMServiceBase


class IntentFactory:
    """
    Factory for creating intent detector instances.

    Provides methods for creating intent detectors with proper dependency injection.
    """

    @staticmethod
    def create(
        detector_type: str = "rule_based",
        llm_service: LLMServiceBase | None = None,
        embedding_service: Any | None = None,
    ) -> IntentDetector:
        """
        Create an intent detector instance.

        Args:
            detector_type: Type of detector ("rule_based", "llm_based", "hybrid")
            llm_service: LLM service (required for llm_based and hybrid detectors)
            embedding_service: Optional embedding service; with
                ``INTENT_EXEMPLAR_ENABLED`` it wires the vector-recall
                layer (funnel layer 2) into the hybrid detector.

        Returns:
            IntentDetector: Configured intent detector

        Raises:
            ValueError: If detector_type is invalid or llm_service is missing when required
        """
        if detector_type == "rule_based":
            return RuleBasedIntentDetector()

        elif detector_type == "llm_based":
            if llm_service is None:
                raise ValueError("llm_service is required for llm_based detector")
            return LLMIntentDetector(llm_service=llm_service)

        elif detector_type == "hybrid":
            # Import here to avoid circular dependency
            from app.services.intent.hybrid import HybridIntentDetector

            if llm_service is None:
                raise ValueError("llm_service is required for hybrid detector")
            # Create rule-based and LLM-based detectors
            rule_based = RuleBasedIntentDetector()
            llm_based = LLMIntentDetector(llm_service=llm_service)
            exemplar_store = None
            if settings.INTENT_EXEMPLAR_ENABLED and embedding_service is not None:
                from app.services.intent.exemplar_store import create_intent_exemplar_store

                exemplar_store = create_intent_exemplar_store(
                    embedding_service,
                    data_file=settings.INTENT_EXEMPLAR_DATA_FILE or None,
                    threshold=settings.INTENT_EXEMPLAR_SIMILARITY_THRESHOLD,
                    margin=settings.INTENT_EXEMPLAR_MARGIN,
                    retry_backoff_seconds=settings.INTENT_EXEMPLAR_RETRY_BACKOFF_SECONDS,
                )
            return HybridIntentDetector(
                rule_based=rule_based,
                llm_based=llm_based,
                exemplar_store=exemplar_store,
            )

        else:
            raise ValueError(
                f"Unknown detector_type: {detector_type}. Valid options: rule_based, llm_based, hybrid"
            )
