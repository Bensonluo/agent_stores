"""Proactive notification dispatcher: one exactly-once delivery channel.

The price watch established a pattern worth keeping: a rule fires on a
freshly read fact, the trigger is persisted, and the ask is CLAIMED
exactly once — after the turn's reply is durably saved, so a failed
turn never burns the delivery. That pattern is not price-specific.
Restock notices, refund-settled notices and shipment updates all want
the same two things: a persisted trigger, and a single claim that
rides one completion as a structured card.

This module is the channel, not the sources. A ``NotificationSource``
is anything that can hand over at most one pending card per turn; the
dispatcher asks each registered source in order and attaches the first
card it gets. One card per turn on purpose: two asks in one reply
compete for the visitor's answer, and the second would be lost.

Sources are fail-open like every proactive layer: a source that raises
is skipped and logged, never failing the turn it rides on. Ordering is
registration order and is the operator's priority.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from app.models.schemas.commerce import WatchCard

logger = logging.getLogger(__name__)


@runtime_checkable
class NotificationSource(Protocol):
    """A proactive source that can hand over at most one pending card.

    ``claim`` must be idempotent per trigger: calling it again after a
    successful claim yields ``None`` until a new trigger fires. The
    name is used in logs and metrics; keep it stable.
    """

    name: str

    async def claim(self, visitor_id: str) -> WatchCard | None: ...


class NotificationDispatcher:
    """Ask each source for a pending card; attach the first one found."""

    def __init__(self, sources: list[NotificationSource] | None = None) -> None:
        self._sources: list[NotificationSource] = list(sources or [])

    def register(self, source: NotificationSource) -> None:
        """Append a source; later registrations are asked only when the
        earlier ones have nothing pending."""
        self._sources.append(source)

    @property
    def sources(self) -> tuple[NotificationSource, ...]:
        return tuple(self._sources)

    async def claim_next(
        self, visitor_id: str, *, exclude_sources: frozenset[str] = frozenset()
    ) -> WatchCard | None:
        """Return the first pending card any source hands over, or None.

        Stops at the first card: one ask per turn. A source that raises
        is skipped — a broken proactive layer must never fail the turn
        it rides on.
        """
        if not visitor_id:
            return None
        for source in self._sources:
            if source.name in exclude_sources:
                continue
            try:
                card = await source.claim(visitor_id)
            except Exception:  # noqa: BLE001 - fail-open, like every proactive layer
                logger.warning(
                    "Notification source %s failed to claim; skipping", source.name, exc_info=True
                )
                continue
            if card is not None:
                return card
        return None


__all__ = ["NotificationDispatcher", "NotificationSource"]
