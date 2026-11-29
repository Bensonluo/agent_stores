"""Price watch as a ``NotificationSource``.

The existing :class:`PriceWatchService` already implements the
exactly-once claim (``claim_ask`` flips ``triggered → asked`` in one
transaction). This adapter only exposes it through the dispatcher's
protocol, so ``watch.py`` keeps its current shape and behaviour and the
dispatcher owns the ordering. When other proactive sources arrive
(restock, refund-settled), they implement the same two methods.
"""

from __future__ import annotations

from app.models.schemas.commerce import WatchCard
from app.services.commerce.notification import NotificationSource
from app.services.commerce.watch import PriceWatchService


class PriceWatchSource(NotificationSource):
    """Hand the dispatcher the price watch's pending ask, exactly once."""

    name = "price_watch"

    def __init__(self, service: PriceWatchService) -> None:
        self._service = service

    async def claim(self, visitor_id: str) -> WatchCard | None:
        return await self._service.claim_ask(visitor_id)


__all__ = ["PriceWatchSource"]
