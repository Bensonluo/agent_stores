"""Process-local guest index. No visitor text, orders or decisions go to Redis."""

import asyncio
import hashlib
import math
from collections import OrderedDict
from contextlib import suppress
from time import monotonic

import httpx

from app.core.exceptions import ExternalServiceError
from app.services.embeddings.base import EmbeddingResult
from app.services.embeddings.glm_embeddings import GLMEmbeddingService
from app.services.intent.exemplar_store import ExemplarMatch, IntentExemplar, IntentExemplarStore


class GuestEmbeddings(GLMEmbeddingService):
    """Use the existing GLM endpoint, batching and auth with a fixed vector space."""

    def __init__(self, api_key: str):
        super().__init__(api_key=api_key, model="embedding-2")

    async def _request_batch(self, batch: list[str]) -> httpx.Response:
        # Only retry a failed initialization batch. Never delay a single query
        # or retry authorization, quota or input errors.
        if len(batch) <= 1:
            return await super()._request_batch(batch)
        try:
            async with asyncio.timeout(10):
                return await super()._request_batch(batch)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code < 500:
                raise
        except (httpx.TransportError, TimeoutError):
            pass
        await asyncio.sleep(0.25)
        async with asyncio.timeout(10):
            return await super()._request_batch(batch)

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        # Table initialization runs off the request path. Individual requests
        # already have a tighter deadline shared with catalog discovery.
        try:
            async with asyncio.timeout(60 if len(texts) > 1 else 0.35):
                result = await super().embed(texts)
        except ExternalServiceError:
            # Keep provider payloads out of the shared store's fallback logs.
            raise RuntimeError("Guest embedding request failed") from None
        if len(result.embeddings) != len(texts) or any(
            len(v) != self.dimensions or not all(map(math.isfinite, v)) or not any(v)
            for v in result.embeddings
        ):
            raise ValueError("Invalid guest embedding batch")
        return result


class GuestGLMRecall(IntentExemplarStore):
    def __init__(
        self,
        client: GuestEmbeddings,
        entries: list[IntentExemplar],
        threshold: float,
        margin: float,
        retry_backoff_seconds: float,
    ):
        super().__init__(client, entries, threshold, margin, retry_backoff_seconds)
        self.client = client
        self._retry: asyncio.Task[bool] | None = None
        self._hits: OrderedDict[bytes, tuple[float, ExemplarMatch]] = OrderedDict()

    async def match_label(self, query: str) -> ExemplarMatch | None:
        if self._vectors is None:
            # Never put a six-batch rebuild under the one-turn router deadline.
            # The normal startup task holds the same single-flight build lock.
            if (
                not self._lock.locked()
                and monotonic() >= self._next_build_retry_at
                and (self._retry is None or self._retry.done())
            ):
                self._retry = asyncio.create_task(self.warmup(), name="guest-index-retry")
            return None

        # Cache only successful, context-free label scores. The caller still
        # checks the active catalog, pending actions and request scope each turn.
        key = hashlib.sha256(query.encode()).digest()
        cached = self._hits.get(key)
        if cached and cached[0] > monotonic():
            self._hits.move_to_end(key)
            return cached[1]
        hit = await super().match_label(query)
        if hit is not None:
            self._hits[key] = (monotonic() + 300, hit)
            self._hits.move_to_end(key)
            if len(self._hits) > 128:
                self._hits.popitem(last=False)
        return hit

    async def close(self) -> None:
        if self._retry:
            self._retry.cancel()
            with suppress(asyncio.CancelledError):
                await self._retry
        self._hits.clear()
        await self.client.close()
