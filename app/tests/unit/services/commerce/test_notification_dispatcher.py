"""Notification dispatcher: one card per turn, exactly once, fail-open.

The dispatcher is the channel that price watch (and future proactive
sources) ride on. Pinned: the first source with a pending card wins and
later sources are not asked; a source that raises is skipped without
failing the turn; an empty visitor yields nothing; and the price-watch
adapter preserves the service's exactly-once claim.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

from app.models.schemas.commerce import WatchCard
from app.services.commerce.notification import NotificationDispatcher, NotificationSource
from app.services.commerce.watch_source import PriceWatchSource


def _card(sku: str = "SKU-00000001") -> WatchCard:
    return WatchCard(
        watch_id="11111111-1111-4111-8111-111111111111",
        sku_id=sku,
        sku_name="测试商品",
        target_price_minor=1000,
        current_price_minor=900,
        triggered_at=datetime.now(UTC),
        expires_at=datetime.now(UTC),
    )


class _StubSource:
    def __init__(self, name: str, cards: list[WatchCard | None], *, raise_on: int = -1) -> None:
        self.name = name
        self._cards = list(cards)
        self._raise_on = raise_on
        self.calls = 0

    async def claim(self, visitor_id: str) -> WatchCard | None:
        self.calls += 1
        if self.calls == self._raise_on:
            raise RuntimeError(f"{self.name} is down")
        return self._cards.pop(0) if self._cards else None


class TestDispatcher:
    async def test_excluded_price_watch_leaves_other_notifications_available(self) -> None:
        watch = _StubSource("price_watch", [_card()])
        other_card = _card("SKU-00000002")
        other = _StubSource("other", [other_card])
        dispatcher = NotificationDispatcher([watch, other])
        assert (
            await dispatcher.claim_next("v", exclude_sources=frozenset({"price_watch"}))
            is other_card
        )
        assert watch.calls == 0
        assert other.calls == 1

    async def test_first_source_with_a_card_wins(self) -> None:
        card = _card()
        first = _StubSource("first", [None])
        second = _StubSource("second", [card])
        dispatcher = NotificationDispatcher([first, second])
        assert await dispatcher.claim_next("visitor-1") is card

    async def test_later_sources_are_not_asked_once_a_card_is_found(self) -> None:
        card = _card()
        first = _StubSource("first", [card])
        second = _StubSource("second", [_card("SKU-00000002")])
        await NotificationDispatcher([first, second]).claim_next("visitor-1")
        assert second.calls == 0

    async def test_one_card_per_turn(self) -> None:
        first = _StubSource("first", [_card("SKU-00000001")])
        second = _StubSource("second", [_card("SKU-00000002")])
        dispatcher = NotificationDispatcher([first, second])
        got = [await dispatcher.claim_next("v"), await dispatcher.claim_next("v")]
        assert [c.sku_id if c else None for c in got] == ["SKU-00000001", "SKU-00000002"]

    async def test_a_failing_source_is_skipped_not_fatal(self) -> None:
        card = _card()
        broken = _StubSource("broken", [], raise_on=1)
        healthy = _StubSource("healthy", [card])
        assert await NotificationDispatcher([broken, healthy]).claim_next("v") is card

    async def test_all_sources_failing_yields_none(self) -> None:
        broken_a = _StubSource("a", [], raise_on=1)
        broken_b = _StubSource("b", [], raise_on=1)
        assert await NotificationDispatcher([broken_a, broken_b]).claim_next("v") is None

    async def test_empty_visitor_yields_none_without_asking(self) -> None:
        source = _StubSource("s", [_card()])
        assert await NotificationDispatcher([source]).claim_next("") is None
        assert source.calls == 0

    async def test_no_sources_yields_none(self) -> None:
        assert await NotificationDispatcher().claim_next("v") is None

    async def test_register_appends_and_is_asked_last(self) -> None:
        first = _StubSource("first", [_card("SKU-00000001")])
        second = _StubSource("second", [_card("SKU-00000002")])
        dispatcher = NotificationDispatcher([first])
        dispatcher.register(second)
        got = await dispatcher.claim_next("v")
        assert got is not None and got.sku_id == "SKU-00000001"
        assert [s.name for s in dispatcher.sources] == ["first", "second"]

    def test_stub_satisfies_the_protocol(self) -> None:
        assert isinstance(_StubSource("s", []), NotificationSource)


class TestPriceWatchAdapter:
    """The adapter only delegates; exactly-once is the service's own
    contract and is pinned in test_price_watch.py. Here we pin that the
    adapter forwards the visitor id and returns whatever claim_ask returns,
    so wiring the dispatcher cannot silently change the delivery."""

    async def test_adapter_delegates_to_claim_ask(self) -> None:
        service = Mock()
        card = _card()
        service.claim_ask = AsyncMock(return_value=card)
        source = PriceWatchSource(service)
        assert source.name == "price_watch"
        assert await source.claim("visitor-x") is card
        service.claim_ask.assert_awaited_once_with("visitor-x")

    async def test_adapter_passes_through_a_none(self) -> None:
        service = Mock()
        service.claim_ask = AsyncMock(return_value=None)
        assert await PriceWatchSource(service).claim("visitor-x") is None

    async def test_adapter_satisfies_the_protocol(self) -> None:
        assert isinstance(PriceWatchSource(Mock()), NotificationSource)
