"""Guest-only GLM recall. The embedding transport is mocked in every query."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config.settings import settings
from app.core.exceptions import ExternalServiceError
from app.services.embeddings.base import EmbeddingResult
from app.services.embeddings.glm_embeddings import GLMEmbeddingService
from app.services.intent.exemplar_store import IntentExemplar
from app.services.intent.guest_funnel import (
    GuestIntentFunnel,
    close_guest_intent_funnel,
    get_guest_intent_funnel,
)
from app.services.intent.guest_glm import GuestEmbeddings, GuestGLMRecall


async def test_provider_selection_is_independent_of_support(monkeypatch):
    monkeypatch.setattr(settings, "GUEST_INTENT_FUNNEL_ENABLED", True)
    monkeypatch.setattr(settings, "GUEST_INTENT_VECTOR_ENABLED", True)
    monkeypatch.setattr(settings, "GUEST_INTENT_EMBEDDING_PROVIDER", "auto")
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "glm")
    monkeypatch.setattr(settings, "GLM_API_KEY", "test")
    monkeypatch.setattr(settings, "INTENT_EXEMPLAR_ENABLED", False)
    support_threshold = settings.INTENT_EXEMPLAR_SIMILARITY_THRESHOLD
    funnel = get_guest_intent_funnel()
    try:
        assert isinstance(funnel.recall, GuestGLMRecall)
        assert funnel.recall.client.model == "embedding-2"
        assert funnel.recall._threshold == settings.GUEST_INTENT_GLM_THRESHOLD
        assert funnel.recall._margin == settings.GUEST_INTENT_GLM_MARGIN
        offline = get_guest_intent_funnel(allow_remote=False)
        assert offline.recall and not isinstance(offline.recall, GuestGLMRecall)
        monkeypatch.setattr(settings, "GUEST_INTENT_EMBEDDING_PROVIDER", "local")
        assert get_guest_intent_funnel() is offline
        monkeypatch.setattr(settings, "GUEST_INTENT_EMBEDDING_PROVIDER", "glm")
        monkeypatch.setattr(settings, "GUEST_INTENT_VECTOR_ENABLED", False)
        assert get_guest_intent_funnel().recall is None
        monkeypatch.setattr(settings, "GUEST_INTENT_VECTOR_ENABLED", True)
        monkeypatch.setattr(settings, "GLM_API_KEY", None)
        assert get_guest_intent_funnel().recall is None
        assert not settings.INTENT_EXEMPLAR_ENABLED
        assert support_threshold == settings.INTENT_EXEMPLAR_SIMILARITY_THRESHOLD
    finally:
        await close_guest_intent_funnel(funnel)


def batch(*vectors):
    return EmbeddingResult(list(vectors), "embedding-2", 1024, 0)


PRODUCT = [1.0, 0.0] + [0.0] * 1022
SUPPORT = [0.0, 1.0] + [0.0] * 1022


@pytest.fixture
async def index(monkeypatch):
    remote = AsyncMock(return_value=batch(PRODUCT, SUPPORT))
    monkeypatch.setattr(GLMEmbeddingService, "embed", remote)
    entries = [IntentExemplar("catalog_search", ["选商品"]), IntentExemplar("handoff", ["转人工"])]
    recall = GuestGLMRecall(GuestEmbeddings("test"), entries, 0.7, 0.05, 30)
    try:
        yield recall, remote
    finally:
        await recall.close()


async def test_cold_queries_share_one_background_task_and_shutdown_cancels_it(index):
    recall, remote = index
    started = asyncio.Event()

    async def blocked(texts):
        started.set()
        await asyncio.Event().wait()

    remote.side_effect = blocked
    async with asyncio.timeout(1):
        assert await recall.match_label("有其他颜色吗") is None
        task = recall._retry
        assert await recall.match_label("有没有更便宜的") is None
        assert task is not None and recall._retry is task
        await started.wait()
        remote.assert_awaited_once()
        await recall.close()
        assert task.cancelled() and recall.client.client.is_closed


async def test_cache_reuses_scores_but_rechecks_catalog_and_purchase_stage(index):
    recall, remote = index
    funnel = GuestIntentFunnel(recall)
    assert await funnel.warmup()
    remote.return_value = batch(PRODUCT)
    category = SimpleNamespace(category_id="keyboard", name="机械键盘")
    catalog = SimpleNamespace(
        brief=AsyncMock(return_value=None),
        full=SimpleNamespace(categories=[category]),
        previous_category="keyboard",
    )
    text = "有比这个便宜的吗"
    for _ in range(2):
        hit = await funnel.select(text, None, catalog)
        assert hit and hit.route == "shopping" and hit.layer == "vector_recall"
    assert await funnel.select(text, SimpleNamespace(stage="awaiting_payment"), catalog) is None
    catalog.previous_category = None
    assert await funnel.select(text, None, catalog) is None
    assert remote.await_count == 2  # index + one query


async def test_invalid_batch_defers_and_respects_build_backoff(index):
    recall, remote = index
    remote.return_value = batch(PRODUCT, [1.0])
    assert not await recall.warmup()
    assert await recall.match_label("便宜一点") is None
    assert remote.await_count == 1  # within build backoff


async def test_query_errors_and_timeout_are_misses_and_recover(index):
    recall, remote = index
    assert await recall.warmup()
    text = "有其他颜色吗"
    remote.side_effect = ExternalServiceError("GLM Embeddings")
    assert await recall.match_label(text) is None
    remote.side_effect = None
    remote.return_value = batch([1.0])
    assert await recall.match_label(text) is None

    async def stalled(texts):
        await asyncio.Event().wait()

    remote.side_effect = stalled
    async with asyncio.timeout(1):
        assert await recall.match_label(text) is None
    remote.side_effect = None
    remote.return_value = batch(PRODUCT)
    assert (await recall.match_label(text)).label == "catalog_search"


@pytest.mark.parametrize(("size", "status", "calls"), [(65, 500, 3), (2, 429, 1), (1, 500, 1)])
async def test_only_transient_background_batches_retry(monkeypatch, size, status, calls):
    client = GuestEmbeddings("test")
    sizes = []

    async def respond(url, *, json, headers):
        n = len(json["input"])
        sizes.append(n)
        failed = len(sizes) == 1
        return httpx.Response(
            status if failed else 200,
            request=httpx.Request("POST", "https://example.org/embeddings"),
            json={"data": [{"index": i, "embedding": PRODUCT} for i in range(n)]},
        )

    monkeypatch.setattr(client.client, "post", respond)
    try:
        if calls > 1:
            result = await client.embed(["test"] * size)
            assert len(result.embeddings) == size
            assert sizes == [64, 64, 1]
        else:
            with pytest.raises(RuntimeError, match="Guest embedding request failed"):
                await client.embed(["test"] * size)
        assert len(sizes) == calls
    finally:
        await client.close()
