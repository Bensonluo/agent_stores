"""LLM call resilience: retry with backoff, circuit breaker, provider failover.

At 800K-1M daily requests every API replica shares the same upstream LLM
quota. A single provider hiccup (429, 503, timeout) would otherwise stall
in-flight requests across all replicas at once. This module wraps the
provider chain with:

- **Retry with exponential backoff** for transient failures
  (timeouts, 429/5xx), so brief blips self-heal.
- **Per-provider circuit breaker**: after N consecutive failures a
  provider is skipped for a recovery window instead of adding its
  latency to every request; one probe request re-admits it.
- **Failover**: providers are tried in configured priority order
  (GLM → OpenAI → Anthropic); a hard failure on the primary serves
  from the next configured provider.

Non-transient errors (4xx auth/validation) are never retried — they
fail over immediately, and if every provider is exhausted the last
error is raised unchanged.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from app.core.exceptions import ExternalServiceError
from app.services.llm.base import LLMMessage, LLMResponse, LLMServiceBase
from app.services.llm.reasoning_filter import ReasoningFilter, strip_reasoning

logger = logging.getLogger(__name__)

# HTTP statuses worth retrying: request timeouts, rate limits, upstream blips.
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def is_transient(exc: BaseException) -> bool:
    """Whether an exception is worth retrying on the same provider."""
    if isinstance(exc, ExternalServiceError):
        return exc.status_code is None or exc.status_code in RETRYABLE_STATUS_CODES
    return False


class CircuitBreaker:
    """Single-provider circuit breaker (closed → open → half-open).

    Not thread-safe by design: FastAPI runs one event loop per process
    and this class only has synchronous, non-blocking state updates.
    """

    def __init__(self, failure_threshold: int = 5, recovery_seconds: float = 30.0) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._cooldown_seconds = recovery_seconds
        self._probing = False

    @property
    def state(self) -> str:
        """One of "closed", "open", "half_open"."""
        if self._opened_at is None:
            return "closed"
        if time.monotonic() - self._opened_at >= self._cooldown_seconds:
            return "half_open"
        return "open"

    @property
    def available(self) -> bool:
        """Inspect availability without reserving a half-open probe."""
        return self.state == "closed" or (self.state == "half_open" and not self._probing)

    def allow(self) -> bool:
        """Whether a call to this provider may be attempted now."""
        state = self.state
        if state == "half_open" and not self._probing:
            self._probing = True
            return True
        return state == "closed"

    def abandon_probe(self) -> None:
        """Cancellation is not an upstream failure. Allow a fresh probe."""
        self._probing = False

    def record_success(self) -> None:
        """Reset the breaker after a successful call."""
        self._consecutive_failures = 0
        self._opened_at = None
        self._cooldown_seconds = self._recovery_seconds
        self._probing = False

    def record_failure(self, *, permanent: bool = False) -> None:
        """An account failure cannot recover by retrying the same request."""
        self._probing = False
        self._consecutive_failures = (
            self._failure_threshold if permanent else self._consecutive_failures + 1
        )
        if self._consecutive_failures >= self._failure_threshold:
            if self.state != "open":
                logger.warning(
                    "LLM circuit opened after %d consecutive failures", self._consecutive_failures
                )
            # Account failures generally need external intervention.
            # Allow more time for recovery while preserving the configured
            # transient failure window. Zero explicitly disables delay.
            if permanent and self._recovery_seconds > 0:
                self._cooldown_seconds = max(self._recovery_seconds, 300.0)
            self._opened_at = time.monotonic()


class ResilientLLMService(LLMServiceBase):
    """Retrying, circuit-broken, failover-capable LLM service chain.

    Wraps a prioritized list of ``(name, service)`` providers. The first
    entry is the primary; the rest are failover targets in order.
    """

    def __init__(
        self,
        providers: Sequence[tuple[str, LLMServiceBase]],
        *,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        circuit_failure_threshold: int = 5,
        circuit_recovery_seconds: float = 30.0,
        generation_budget_seconds: float | None = None,
        tracer: Any = None,
    ) -> None:
        if not providers:
            raise ValueError("ResilientLLMService requires at least one provider")
        self._providers: list[tuple[str, LLMServiceBase]] = list(providers)
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(circuit_failure_threshold, circuit_recovery_seconds)
            for name, _ in self._providers
        }
        # Single-provider calls retain their transport timeout and retry policy.
        self._generation_budget = generation_budget_seconds if len(providers) > 1 else None
        self._tracer = tracer
        # Mirror the primary's identity for prompt building / tracing.
        primary = self._providers[0][1]
        self.model = primary.model
        self.max_tokens = primary.max_tokens
        self.temperature = primary.temperature

    @property
    def provider_names(self) -> list[str]:
        """Configured provider names, priority order."""
        return [name for name, _ in self._providers]

    def breaker_state(self, name: str) -> str:
        """Expose breaker state for observability and tests."""
        return self._breakers[name].state

    async def generate(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._tracer is None:
            return await self._generate_with_failover(
                messages, max_tokens=max_tokens, temperature=temperature, **kwargs
            )
        async with self._tracer.trace_generate(model=self.model):
            return await self._generate_with_failover(
                messages, max_tokens=max_tokens, temperature=temperature, **kwargs
            )

    async def generate_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Run function-calling through the same retry/failover chain."""
        return await self._generate_with_failover(
            messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    async def _generate_with_failover(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        last_exc: BaseException = ExternalServiceError("llm-chain", "no provider available")
        loop = asyncio.get_running_loop()
        budget = self._generation_budget
        deadline = loop.time() + budget if budget and budget > 0 else None
        for index, (name, service) in enumerate(self._providers):
            if deadline is not None and loop.time() >= deadline:
                break
            breaker = self._breakers[name]
            probe = breaker.state == "half_open"
            if not breaker.allow():
                logger.info("Skipping provider %s: circuit open", name)
                continue
            # Keep room for the next available provider. Retries and their
            # backoff share this slice; no single timeout starts a fresh slice.
            provider_deadline = deadline
            if deadline is not None:
                now = loop.time()
                remaining = sum(
                    self._breakers[key].available for key, _ in self._providers[index + 1 :]
                )
                # Share across up to three contenders so adding a fourth or
                # fifth fallback cannot starve an otherwise healthy primary.
                provider_deadline = now + (deadline - now) / min(3, 1 + remaining)
            for attempt in range(self._max_retries + 1):
                try:
                    if provider_deadline is not None and loop.time() >= provider_deadline:
                        raise TimeoutError
                    async with asyncio.timeout_at(provider_deadline):
                        response = await service.generate(
                            messages, max_tokens=max_tokens, temperature=temperature, **kwargs
                        )
                    visible_content = strip_reasoning(response.content or "")
                    if not visible_content.strip() and not response.tool_calls:
                        breaker.record_failure()
                        last_exc = ExternalServiceError(
                            service=name,
                            message="provider returned no visible response text",
                            status_code=502,
                        )
                        logger.warning(
                            "Provider %s returned no visible response text; trying next provider",
                            name,
                        )
                        break
                    breaker.record_success()
                    return response
                except TimeoutError as exc:
                    breaker.record_failure()
                    last_exc = (
                        ExternalServiceError(name, "provider response timed out", status_code=504)
                        if deadline is not None
                        else exc
                    )
                    logger.warning("Provider %s timed out; switching provider", name)
                    break
                except asyncio.CancelledError:
                    if probe:
                        breaker.abandon_probe()
                    raise
                except ExternalServiceError as exc:
                    last_exc = exc
                    breaker.record_failure(
                        permanent=len(self._providers) > 1 and exc.status_code in {401, 402}
                    )
                    delay = self._backoff_base * (2**attempt)
                    if (
                        not is_transient(exc)
                        or attempt == self._max_retries
                        or breaker.state != "closed"
                        or (
                            provider_deadline is not None
                            and (exc.status_code == 429 or loop.time() + delay >= provider_deadline)
                        )
                    ):
                        logger.warning(
                            "Provider %s failed after %d attempt(s): %s",
                            name,
                            attempt + 1,
                            exc,
                        )
                        break
                    await asyncio.sleep(delay)
                    if breaker.state != "closed":
                        break
                except Exception as exc:
                    # Unexpected errors are treated as non-transient: no
                    # retry, straight to the next provider.
                    last_exc = exc
                    breaker.record_failure()
                    logger.warning("Provider %s raised unexpected error: %s", name, exc)
                    break
        raise last_exc

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Stream with failover before the first token only.

        Once a chunk has been yielded the consumer owns partial output,
        so mid-stream failures propagate instead of restarting on
        another provider (which would duplicate the already-sent text).
        """
        if self._tracer is None:
            async for chunk in self._generate_stream_with_failover(
                messages, max_tokens=max_tokens, temperature=temperature, **kwargs
            ):
                yield chunk
            return
        async with self._tracer.trace_generate(model=self.model):
            async for chunk in self._generate_stream_with_failover(
                messages, max_tokens=max_tokens, temperature=temperature, **kwargs
            ):
                yield chunk

    async def _generate_stream_with_failover(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Failover/retry loop behind ``generate_stream`` (see its docstring)."""
        last_exc: BaseException = ExternalServiceError("llm-chain", "no provider available")
        for name, service in self._providers:
            breaker = self._breakers[name]
            probe = breaker.state == "half_open"
            if not breaker.allow():
                logger.info("Skipping provider %s: circuit open", name)
                continue
            for attempt in range(self._max_retries + 1):
                yielded = False
                try:
                    reasoning_filter = ReasoningFilter()
                    async for chunk in service.generate_stream(
                        messages, max_tokens=max_tokens, temperature=temperature, **kwargs
                    ):
                        visible = reasoning_filter.feed(chunk)
                        if not visible:
                            continue
                        yielded = True
                        yield visible
                    visible_tail = reasoning_filter.flush()
                    if visible_tail:
                        yielded = True
                        yield visible_tail
                    if not yielded:
                        breaker.record_failure()
                        last_exc = ExternalServiceError(
                            service=name,
                            message="provider returned no visible stream text",
                            status_code=502,
                        )
                        logger.warning(
                            "Provider %s returned no visible stream text; trying next provider",
                            name,
                        )
                        break
                    breaker.record_success()
                    return
                except (asyncio.CancelledError, GeneratorExit):
                    if probe:
                        breaker.abandon_probe()
                    raise
                except ExternalServiceError as exc:
                    breaker.record_failure(
                        permanent=len(self._providers) > 1 and exc.status_code in {401, 402}
                    )
                    if yielded:
                        raise
                    last_exc = exc
                    if (
                        not is_transient(exc)
                        or attempt == self._max_retries
                        or breaker.state != "closed"
                    ):
                        logger.warning(
                            "Provider %s stream failed after %d attempt(s): %s",
                            name,
                            attempt + 1,
                            exc,
                        )
                        break  # next provider
                    await asyncio.sleep(self._backoff_base * (2**attempt))
                except Exception as exc:
                    breaker.record_failure()
                    if yielded:
                        raise
                    last_exc = exc
                    logger.warning("Provider %s stream raised unexpected error: %s", name, exc)
                    break
        raise last_exc

    def estimate_tokens(self, text: str) -> int:
        """Delegate to the primary provider (local heuristic, no I/O)."""
        return self._providers[0][1].estimate_tokens(text)

    async def count_tokens(self, messages: list[LLMMessage]) -> int:
        """Delegate to the primary provider."""
        return await self._providers[0][1].count_tokens(messages)
