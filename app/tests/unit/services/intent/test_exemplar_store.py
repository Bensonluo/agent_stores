"""Intent exemplar store contract tests (layer 2 vector recall).

Fake embedding service only at the network seam — deterministic unit
vectors with known cosines, no model, no key, mirroring the FAQ fast
path's test doctrine. The load contract mirrors the FAQ loader; the
failure contract deliberately does NOT mirror the FAQ latch: a failed
bulk embed backs off and retries, it never disables the layer.
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from app.models.enums.intent import Intent
from app.services.intent.exemplar_store import (
    IntentExemplar,
    IntentExemplarStore,
    create_intent_exemplar_store,
    load_intent_exemplars,
)


class FakeEmbedder:
    """Deterministic embedder: known texts map to fixed unit vectors."""

    def __init__(self, vectors: dict[str, list[float]], fail_first_calls: int = 0) -> None:
        self._vectors = vectors
        self._fail_first_calls = fail_first_calls
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]):
        self.calls.append(list(texts))
        if self._fail_first_calls > 0:
            self._fail_first_calls -= 1
            raise RuntimeError("embedder down")

        class Result:
            def __init__(self, embeddings: list[list[float]]) -> None:
                self.embeddings = embeddings
                self.model = "fake"
                self.dimensions = len(embeddings[0]) if embeddings else 0
                self.tokens_used = 0

        return Result([self._vectors.get(text, [0.0, 0.0, 1.0]) for text in texts])


REFUND_VEC = [1.0, 0.0, 0.0]
RETURN_VEC = [0.0, 1.0, 0.0]
# Deliberately close to REFUND_VEC (cosine ≈ 0.898) — exercises the
# confusable pair without collapsing it.
RETURNISH_OF_REFUND = [0.97, 0.24, 0.0]


def _store(embedder: FakeEmbedder, **kwargs: float) -> IntentExemplarStore:
    entries = [
        IntentExemplar(label="refund", texts=["退款", "把钱退给我"]),
        IntentExemplar(label="return", texts=["退货", "我想换货"]),
    ]
    defaults: dict[str, float] = {"threshold": 0.82, "margin": 0.06}
    defaults.update(kwargs)
    return IntentExemplarStore(embedding_service=embedder, entries=entries, **defaults)


async def test_match_returns_label_above_threshold_and_margin() -> None:
    embedder = FakeEmbedder(
        {"退款": REFUND_VEC, "把钱退给我": REFUND_VEC, "退货": RETURN_VEC, "我想换货": RETURN_VEC}
    )
    store = _store(embedder)
    result = await store.match("退款")
    assert result is not None
    assert result.intent is Intent.REFUND
    assert result.metadata is not None
    assert result.metadata["method"] == "vector_recall"
    assert result.metadata["score"] >= 0.82


async def test_match_miss_below_threshold_returns_none() -> None:
    embedder = FakeEmbedder(
        {"退款": REFUND_VEC, "把钱退给我": REFUND_VEC, "退货": RETURN_VEC, "我想换货": RETURN_VEC}
    )
    store = _store(embedder)
    # The fallback vector [0,0,1] is orthogonal to every exemplar → score 0.
    assert await store.match("hello world whatever") is None


async def test_confusable_pair_margin_blocks_close_runner_up() -> None:
    embedder = FakeEmbedder(
        {
            "退款": REFUND_VEC,
            "把钱退给我": REFUND_VEC,
            "退货": RETURNISH_OF_REFUND,
            "我想换货": RETURNISH_OF_REFUND,
        }
    )
    store = _store(embedder)
    # The return exemplars sit ~0.97 from the refund query vector: the
    # top label clears the threshold but the label gap (~0.03) is under
    # the margin, so the guard refuses an ambiguous verdict.
    assert await store.match("退款") is None


async def test_single_class_table_passes_without_margin_competition() -> None:
    embedder = FakeEmbedder({"退款": REFUND_VEC, "把钱退给我": REFUND_VEC})
    store = IntentExemplarStore(
        embedding_service=embedder,
        entries=[IntentExemplar(label="refund", texts=["退款", "把钱退给我"])],
        threshold=0.82,
        margin=0.06,
    )
    result = await store.match("退款")
    assert result is not None and result.intent is Intent.REFUND


async def test_empty_query_is_none_without_embedder_call() -> None:
    embedder = FakeEmbedder({})
    store = _store(embedder)
    assert await store.match("   ") is None
    assert embedder.calls == []


async def test_empty_entries_store_is_disabled() -> None:
    store = IntentExemplarStore(embedding_service=FakeEmbedder({}), entries=[])
    assert await store.match("退款") is None


async def test_bulk_embed_failure_backs_off_then_recovers() -> None:
    """The FAQ-latch regression guard: a failed build must NOT latch off."""
    embedder = FakeEmbedder(
        {
            "退款": REFUND_VEC,
            "把钱退给我": REFUND_VEC,
            "退货": RETURN_VEC,
            "我想换货": RETURN_VEC,
        },
        fail_first_calls=1,
    )
    store = _store(embedder, retry_backoff_seconds=0.02)

    first = await store.match("退款")
    assert first is None  # degraded for this turn
    assert store._vectors is None  # latched OFF would be []; None = retryable
    assert store._next_build_retry_at > 0.0

    await asyncio.sleep(0.05)  # backoff window elapses
    second = await store.match("退款")
    assert second is not None and second.intent is Intent.REFUND
    assert store._consecutive_build_failures == 0
    assert store._next_build_retry_at == 0.0


async def test_backoff_window_suppresses_embedder_calls() -> None:
    embedder = FakeEmbedder({}, fail_first_calls=10_000)
    store = _store(embedder, retry_backoff_seconds=60.0)
    await store.match("退款")
    calls_after_first = len(embedder.calls)
    assert calls_after_first == 1  # one bulk attempt
    await store.match("退货")
    await store.match("换个货")
    assert len(embedder.calls) == calls_after_first  # suppressed inside window


# ---------------------------------------------------------------------------
# Loader contract
# ---------------------------------------------------------------------------


def _write(tmp_path: Path, payload: str) -> str:
    file = tmp_path / "exemplars.json"
    file.write_text(payload, encoding="utf-8")
    return str(file)


def test_load_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_intent_exemplars(tmp_path / "nope.json") == []


def test_load_malformed_entries_skipped(tmp_path: Path) -> None:
    payload = (
        '[{"label": "refund", "texts": ["退款"]},'
        '{"label": "return"},'
        '{"texts": ["x"]},'
        '{"label": "not_a_real_intent", "texts": ["x"]},'
        '{"label": "policy", "texts": ["", "保修多久"]}]'
    )
    entries = load_intent_exemplars(_write(tmp_path, payload))
    labels = [entry.label for entry in entries]
    assert labels == ["refund", "policy"]
    assert entries[1].texts == ["保修多久"]


def test_load_invalid_json_is_empty(tmp_path: Path) -> None:
    assert load_intent_exemplars(_write(tmp_path, "not json at all")) == []


def test_create_factory_none_when_no_entries(tmp_path: Path) -> None:
    store = create_intent_exemplar_store(FakeEmbedder({}), data_file=str(tmp_path / "missing.json"))
    assert store is None


async def test_create_factory_builds_store(tmp_path: Path) -> None:
    payload = '[{"label": "refund", "texts": ["退款"]}]'
    store = create_intent_exemplar_store(FakeEmbedder({}), data_file=_write(tmp_path, payload))
    assert store is not None
    # Unknown texts share the embedder's deterministic fallback vector,
    # so the identical query and exemplar score 1.0 → clean verdict.
    result = await store.match("退款")
    assert result is not None and result.intent is Intent.REFUND


def test_loader_rejects_non_list_root(tmp_path: Path) -> None:
    assert load_intent_exemplars(_write(tmp_path, '{"label": "refund"}')) == []


def test_shipped_exemplar_library_loads() -> None:
    """Guard the bundled library: every class present, healthy volume."""
    from app.services.intent.exemplar_store import DEFAULT_INTENT_EXEMPLAR_FILE

    entries = load_intent_exemplars(DEFAULT_INTENT_EXEMPLAR_FILE)
    labels = {entry.label for entry in entries}
    assert labels >= {"refund", "return", "query_order", "track_shipping", "complaint"}
    assert {"faq", "policy", "chitchat", "greeting", "handoff"} <= labels
    assert sum(len(entry.texts) for entry in entries) >= 300


def test_intent_golden_set_loads() -> None:
    """The eval's input contract: ≥120 valid labeled cases."""
    from app.services.evaluation.intent_eval import load_intent_cases

    cases = load_intent_cases()
    assert len(cases) >= 120
    assert {case.expected for case in cases} >= {
        "refund",
        "return",
        "query_order",
        "track_shipping",
        "complaint",
        "faq",
        "policy",
        "chitchat",
        "greeting",
        "handoff",
    }


@pytest.mark.parametrize(
    "query",
    ["退款", "把钱退给我", "退货", "我想换货"],
)
async def test_all_exemplar_texts_embedded_for_matching(query: str) -> None:
    embedder = FakeEmbedder(
        {
            "退款": REFUND_VEC,
            "把钱退给我": REFUND_VEC,
            "退货": RETURN_VEC,
            "我想换货": RETURN_VEC,
        }
    )
    store = _store(embedder)
    result = await store.match(query)
    expected = Intent.REFUND if query in {"退款", "把钱退给我"} else Intent.RETURN
    assert result is not None and result.intent is expected


class TestNegationGate:
    """Embeddings cannot see negation: '不退款' and '退款' are near-identical
    in vector space, so a negated query scores HIGH against affirmative
    refund exemplars. The recall layer must refuse to classify negated
    requests and let the LLM (and admission's negation rules) handle them.
    """

    class _ConstantEmbedder:
        """Every text maps to the same unit vector: cosine 1.0 with everything."""

        api_key = "test"
        model = "constant"
        calls = 0

        async def embed(self, texts: list[str]) -> Any:
            self.calls += len(texts)

            class Result:
                def __init__(self, n: int) -> None:
                    self.embeddings = [[1.0, 0.0, 0.0]] * n
                    self.model = "constant"
                    self.dimensions = 3
                    self.tokens_used = 0

            return Result(len(texts))

        def estimate_tokens(self, text: str) -> int:
            return len(text)

        async def count_tokens(self, messages: Any) -> int:
            return 0

    def _store(self) -> IntentExemplarStore:
        entries = [
            IntentExemplar(label="refund", texts=["退款", "我要退款"]),
            IntentExemplar(label="query_order", texts=["查订单"]),
        ]
        return IntentExemplarStore(embedding_service=self._ConstantEmbedder(), entries=entries)

    async def test_negated_query_is_never_classified(self) -> None:
        store = self._store()
        for query in ("我不打算退款了", "不要退款", "别给我退了", "不退钱"):
            assert await store.match(query) is None, query

    async def test_negation_gate_runs_before_embedding(self) -> None:
        """A negated query costs zero embedder calls: the gate fires first."""
        store = self._store()
        embedder = store._embeddings
        await store.match("我不打算退款了")
        assert embedder.calls == 0  # gate before any embed call
