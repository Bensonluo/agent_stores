"""
Factory for creating LLM service instances.

Provides a simple interface for creating LLM clients based on configuration.
"""

import logging
from typing import TYPE_CHECKING

from app.config.settings import get_settings
from app.core.exceptions import ValidationError
from app.services.llm.anthropic_client import AnthropicClient
from app.services.llm.base import LLMServiceBase
from app.services.llm.glm_client import GLMClient
from app.services.llm.kimi_client import KimiCodingClient
from app.services.llm.openai_client import OpenAIClient
from app.services.llm.resilience import ResilientLLMService

if TYPE_CHECKING:
    from app.services.observability.llm_tracer import LLMTracer

logger = logging.getLogger(__name__)


def _build_llm_tracer() -> "LLMTracer | None":
    """Construct the LLM tracer, degrading to None when OTel is broken.

    Tracing must never gate LLM availability: a broken tracing setup
    logs and disables spans rather than failing service creation.
    """
    try:
        from app.services.observability.llm_tracer import LLMTracer

        return LLMTracer()
    except Exception:  # noqa: BLE001 - observability is best-effort
        logger.warning("LLM tracer unavailable; spans disabled", exc_info=True)
        return None


class LLMFactory:
    """
    Factory for creating LLM service instances.

    Supports multiple LLM providers (OpenAI, Anthropic, GLM, MiniMax, Kimi Coding).
    """

    SUPPORTED_PROVIDERS = ["openai", "anthropic", "glm", "minimax", "kimi"]

    @staticmethod
    def create(
        provider: str = "openai",
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMServiceBase:
        """
        Create an LLM service instance for the specified provider.

        Args:
            provider: LLM provider name ("openai", "anthropic", "glm")
            api_key: API key (defaults to environment variable if not provided)
            model: Model name (defaults to provider default if not provided)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            LLMServiceBase: Configured LLM service instance

        Raises:
            ValidationError: If provider is not supported or configuration is invalid

        Examples:
            >>> # Create GLM client with environment variables
            >>> llm = LLMFactory.create(provider="glm")
            >>>
            >>> # Create GLM client with explicit API key
            >>> llm = LLMFactory.create(
            ...     provider="glm",
            ...     api_key="your-api-key",
            ...     model="glm-5.3-flash"
            ... )
            >>>
            >>> # Create OpenAI client
            >>> llm = LLMFactory.create(provider="openai")
        """
        settings = get_settings()

        # Validate provider
        provider = provider.lower()
        if provider not in LLMFactory.SUPPORTED_PROVIDERS:
            raise ValidationError(
                f"Unsupported LLM provider: {provider}. "
                f"Supported providers: {', '.join(LLMFactory.SUPPORTED_PROVIDERS)}"
            )

        # Create client based on provider
        if provider == "openai":
            api_key = api_key or settings.OPENAI_API_KEY
            if not api_key:
                raise ValidationError("OpenAI API key not configured")

            model = model or settings.OPENAI_MODEL
            return OpenAIClient(
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                base_url=settings.OPENAI_BASE_URL,
            )

        elif provider == "anthropic":
            api_key = api_key or settings.ANTHROPIC_API_KEY
            if not api_key:
                raise ValidationError("Anthropic API key not configured")

            model = model or settings.ANTHROPIC_MODEL
            return AnthropicClient(
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        elif provider == "glm":
            api_key = api_key or settings.GLM_API_KEY
            if not api_key:
                raise ValidationError("GLM API key not configured")

            model = model or settings.GLM_MODEL
            return GLMClient(
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        elif provider == "minimax":
            api_key = api_key or settings.MINIMAX_API_KEY
            if not api_key:
                raise ValidationError("MiniMax API key not configured")

            model = model or settings.MINIMAX_MODEL
            # MiniMax speaks the OpenAI Chat Completions protocol
            # (platform.minimax.io/docs/api-reference/text-chat-openai);
            # reuse the OpenAI client against its endpoint.
            return OpenAIClient(
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                base_url=settings.MINIMAX_BASE_URL,
            )

        elif provider == "kimi":
            api_key = api_key or settings.KIMI_API_KEY
            if not api_key:
                raise ValidationError("Kimi Coding API key not configured")

            model = model or settings.KIMI_MODEL
            # Kimi Coding speaks OpenAI Chat Completions, but its coding
            # highspeed models require temperature=1. KimiCodingClient owns
            # that provider constraint so intent callers can keep temp=0.
            return KimiCodingClient(
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                base_url=settings.KIMI_BASE_URL,
            )

        else:
            raise ValidationError(f"Provider {provider} not implemented")

    @staticmethod
    def _create_resilient_light_chain() -> LLMServiceBase:
        """Build MiniMax-primary light tier with GLM as domestic fallback.

        A configured ``GLM_FALLBACK_API_KEY`` adds a last-resort entry with
        the light model so a plan-exhausted primary GLM key cannot take the
        light tier down with it.
        """
        settings = get_settings()
        providers: list[tuple[str, LLMServiceBase]] = [
            (
                "minimax",
                LLMFactory.create(
                    provider="minimax",
                    model=settings.MINIMAX_LIGHT_MODEL,
                ),
            ),
            (
                "glm",
                LLMFactory.create(
                    provider="glm",
                    model=settings.GLM_LIGHT_MODEL,
                ),
            ),
        ]
        if settings.GLM_FALLBACK_API_KEY:
            providers.append(
                (
                    "glm-fallback",
                    LLMFactory.create(
                        provider="glm",
                        api_key=settings.GLM_FALLBACK_API_KEY,
                        model=settings.GLM_LIGHT_MODEL,
                    ),
                )
            )
        return ResilientLLMService(
            providers,
            max_retries=settings.LLM_MAX_RETRIES,
            backoff_base=settings.LLM_RETRY_BACKOFF_BASE,
            circuit_failure_threshold=settings.LLM_CIRCUIT_FAILURE_THRESHOLD,
            circuit_recovery_seconds=settings.LLM_CIRCUIT_RECOVERY_SECONDS,
            generation_budget_seconds=settings.CHAT_STREAM_MAX_SECONDS,
            tracer=_build_llm_tracer(),
        )

    @staticmethod
    def create_light_from_settings(primary: LLMServiceBase) -> LLMServiceBase:
        """Build the light (classification) tier for the primary provider.

        Tier assignment is deterministic at composition time — the graph
        is the router, so no runtime classification call is spent (the
        structural analog of "never route with an LLM call if a regex
        will do"). Returns the primary unchanged when
        ``CHAT_LLM_LIGHT_MODEL`` is unset: single-tier deployments keep
        today's behavior. With MiniMax and GLM both configured, the light
        tier is a resilience chain: MiniMax highspeed stays primary and GLM
        serves as fallback while a MiniMax plan is temporarily exhausted.

        A configured MiniMax key takes the light tier even when
        ``CHAT_LLM_LIGHT_MODEL`` names another provider's model: the
        highspeed variants exist exactly for this latency-sensitive,
        quality-tolerant traffic (user directive 2026-09-30).
        """
        settings = get_settings()
        if settings.MINIMAX_API_KEY and settings.GLM_API_KEY and settings.LLM_RESILIENCE_ENABLED:
            return LLMFactory._create_resilient_light_chain()
        if settings.MINIMAX_API_KEY:
            return LLMFactory.create(
                provider="minimax",
                api_key=settings.MINIMAX_API_KEY,
                model=settings.MINIMAX_LIGHT_MODEL,
            )
        light_model = settings.CHAT_LLM_LIGHT_MODEL
        if not light_model:
            return primary
        if settings.GLM_API_KEY:
            return GLMClient(api_key=settings.GLM_API_KEY, model=light_model)
        if settings.OPENAI_API_KEY:
            return OpenAIClient(api_key=settings.OPENAI_API_KEY, model=light_model)
        if settings.ANTHROPIC_API_KEY:
            return AnthropicClient(api_key=settings.ANTHROPIC_API_KEY, model=light_model)
        return primary

    @staticmethod
    def create_from_settings() -> LLMServiceBase:
        """
        Create LLM service from settings with automatic provider selection.

        Uses the first available API key in the order: GLM, OpenAI, Anthropic.

        Returns:
            LLMServiceBase: Configured LLM service instance

        Raises:
            ValidationError: If no LLM provider is configured

        Examples:
            >>> # Auto-select provider (GLM → MiniMax → Kimi → OpenAI → Anthropic)
            >>> llm = LLMFactory.create_from_settings()
        """
        settings = get_settings()

        # Build the full configured chain in priority order: a hard
        # failure on the primary serves from the next provider. MiniMax and
        # Kimi are domestic coding-plan backups before global providers.
        providers: list[tuple[str, LLMServiceBase]] = []
        if settings.GLM_API_KEY:
            providers.append(
                (
                    "glm",
                    LLMFactory.create(
                        provider="glm",
                        api_key=settings.GLM_API_KEY,
                        model=settings.GLM_MODEL,
                    ),
                )
            )
        if settings.MINIMAX_API_KEY:
            providers.append(
                (
                    "minimax",
                    LLMFactory.create(
                        provider="minimax",
                        api_key=settings.MINIMAX_API_KEY,
                        model=settings.MINIMAX_MODEL,
                    ),
                )
            )
        if settings.KIMI_API_KEY:
            providers.append(
                (
                    "kimi",
                    LLMFactory.create(
                        provider="kimi",
                        api_key=settings.KIMI_API_KEY,
                        model=settings.KIMI_MODEL,
                    ),
                )
            )
        if settings.OPENAI_API_KEY:
            providers.append(
                (
                    "openai",
                    LLMFactory.create(
                        provider="openai",
                        api_key=settings.OPENAI_API_KEY,
                        model=settings.OPENAI_MODEL,
                    ),
                )
            )
        if settings.ANTHROPIC_API_KEY:
            providers.append(
                (
                    "anthropic",
                    LLMFactory.create(
                        provider="anthropic",
                        api_key=settings.ANTHROPIC_API_KEY,
                        model=settings.ANTHROPIC_MODEL,
                    ),
                )
            )
        if settings.GLM_FALLBACK_API_KEY:
            providers.append(
                (
                    "glm-fallback",
                    LLMFactory.create(
                        provider="glm",
                        api_key=settings.GLM_FALLBACK_API_KEY,
                        model=settings.GLM_MODEL,
                    ),
                )
            )

        if not providers:
            raise ValidationError(
                "No LLM provider configured. Please set at least one of: "
                "GLM_API_KEY, MINIMAX_API_KEY, KIMI_API_KEY, OPENAI_API_KEY, "
                "ANTHROPIC_API_KEY, or GLM_FALLBACK_API_KEY"
            )

        if not settings.LLM_RESILIENCE_ENABLED:
            return providers[0][1]

        return ResilientLLMService(
            providers,
            max_retries=settings.LLM_MAX_RETRIES,
            backoff_base=settings.LLM_RETRY_BACKOFF_BASE,
            circuit_failure_threshold=settings.LLM_CIRCUIT_FAILURE_THRESHOLD,
            circuit_recovery_seconds=settings.LLM_CIRCUIT_RECOVERY_SECONDS,
            generation_budget_seconds=settings.CHAT_STREAM_MAX_SECONDS,
            tracer=_build_llm_tracer(),
        )
