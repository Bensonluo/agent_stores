"""Offline provider timing and probe ownership. No transport requests."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.core.exceptions import ExternalServiceError
from app.tests.unit.services.llm.test_resilience import _MSGS, _chain, _FakeProvider


@pytest.mark.parametrize("tools", [True, False])
async def test_slow_provider_releases_the_call_before_the_backup(tools: bool) -> None:
    started = asyncio.Event()
    released = asyncio.Event()

    async def stuck(*_args: object, **_kw: object) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    first, next_ = _FakeProvider("first"), _FakeProvider("next")
    first.generate = AsyncMock(side_effect=stuck)  # type: ignore[method-assign]
    service = _chain(first, next_, generation_budget_seconds=0.2)
    async with asyncio.timeout(1):
        if tools:
            result = await service.generate_with_tools(_MSGS, tools=[{"name": "lookup"}])
        else:
            result = await service.generate(_MSGS)
    assert result.content == "from-next" and started.is_set() and released.is_set()
    first.generate.assert_awaited_once()


@pytest.mark.parametrize("status", [401, 402])
async def test_account_failure_cools_immediately_until_one_probe(status: int) -> None:
    first = _FakeProvider("first", failures=1, status_code=status)
    backup = _FakeProvider("next")
    service = _chain(first, backup, generation_budget_seconds=1)
    await service.generate(_MSGS)
    assert service.breaker_state("first") == "open"
    assert (await service.generate(_MSGS)).content == "from-next"
    assert first.generate_calls == 1


async def test_busy_primary_does_not_fan_out_retries() -> None:
    first = _FakeProvider("first", failures=9, status_code=429)
    service = _chain(first, _FakeProvider("next"), generation_budget_seconds=1)
    assert (await service.generate(_MSGS)).content == "from-next"
    assert first.generate_calls == 1


async def test_backoff_cannot_consume_the_backup_window() -> None:
    first = _FakeProvider("first", failures=9)
    service = _chain(first, _FakeProvider("next"), generation_budget_seconds=1, backoff_base=10)
    async with asyncio.timeout(0.5):
        assert (await service.generate(_MSGS)).content == "from-next"
    assert first.generate_calls == 1


async def test_cancelled_probe_is_not_a_failure_and_releases_its_reservation() -> None:
    first = _FakeProvider("first", failures=1, status_code=401)
    backup = _FakeProvider("next")
    service = _chain(first, backup, generation_budget_seconds=10, circuit_recovery_seconds=0)
    await service.generate(_MSGS)
    entered = asyncio.Event()

    async def wait(*_args: object, **_kwargs: object) -> None:
        entered.set()
        await asyncio.Event().wait()

    original = first.generate
    first.generate = AsyncMock(side_effect=wait)  # type: ignore[method-assign]
    probe = asyncio.create_task(service.generate(_MSGS))
    try:
        async with asyncio.timeout(1):
            await entered.wait()
            assert (await service.generate(_MSGS)).content == "from-next"
    finally:
        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe
    assert backup.generate_calls == 2 and service.breaker_state("first") == "half_open"
    first.generate = original  # type: ignore[method-assign]
    assert (await service.generate(_MSGS)).content == "from-first"
    assert service.breaker_state("first") == "closed"


async def test_single_provider_retains_timeout_and_retry_behavior() -> None:
    first = _FakeProvider("first", failures=1, status_code=429)
    service = _chain(first, generation_budget_seconds=0.001, backoff_base=0.01)
    assert (await service.generate(_MSGS)).content == "from-first"
    assert first.generate_calls == 2


async def test_exhausted_generation_returns_an_upstream_error() -> None:
    async def hang(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    first, second = _FakeProvider("first"), _FakeProvider("second")
    for provider in (first, second):
        provider.generate = AsyncMock(side_effect=hang)  # type: ignore[method-assign]
    async with asyncio.timeout(1):
        with pytest.raises(ExternalServiceError) as error:
            await _chain(first, second, generation_budget_seconds=0.1).generate(_MSGS)
    assert error.value.status_code == 504


def test_account_cooldown_is_longer_than_transient_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.services.llm.resilience as resilience
    from app.services.llm.resilience import CircuitBreaker

    timestamp = 10.0
    monkeypatch.setattr(resilience.time, "monotonic", lambda: timestamp)
    breaker = CircuitBreaker(failure_threshold=1, recovery_seconds=30)
    breaker.record_failure(permanent=True)
    timestamp += 40.0
    assert breaker.state == "open" and not breaker.available
    timestamp += 300.0
    assert breaker.available and breaker.allow() and not breaker.available
    breaker.record_success()
    breaker.record_failure()
    timestamp += 31.0
    assert breaker.available and breaker.state == "half_open"
