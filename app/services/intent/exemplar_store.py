"""Intent exemplar recall — funnel layer ②, between rules and the LLM leg.

Industry four-layer intent funnel: rules → vector recall → small model →
LLM. This module is layer ②: a shipped exemplar library (a few dozen
paraphrases per intent, ``intent_exemplars.json``) embedded once per
process and matched by cosine similarity, so colloquial rewrites the
rule layer cannot hit ("退货咋整", "把钱要回来") resolve without burning
a light-tier LLM call on every turn.

Design notes:

- The pattern deliberately mirrors the FAQ fast path
  (``app/services/faq/store.py``): shipped configuration, one bulk
  embed, in-process dot products. Intent labels are language-neutral,
  so unlike the FAQ table there is NO language filter — a zh query
  matching an EN paraphrase still yields the right label.
- One deliberate departure from the FAQ store: a failed bulk embed
  does NOT permanently disable the layer. The FAQ latch trades
  availability for hot-path latency; here the layer guards the LLM
  budget, so a failure enters an exponential backoff window (the turn
  falls through to the LLM leg as before) and the table rebuilds after
  the window — no permanent latch, no per-request retry storm.
- The layer is an optimization, never a dependency: any failure
  degrades to the existing rules → LLM funnel with unchanged behavior.
- Admission safety is untouched: a recall hit only picks the intent
  label. Speech-act classification, request spans, staged writes and
  confirmation gates all stay in the rule/dialogue layers.
"""

import asyncio
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.models.enums.intent import Intent
from app.services.intent.base import IntentResult

logger = logging.getLogger(__name__)

DEFAULT_INTENT_EXEMPLAR_FILE = Path(__file__).parent / "intent_exemplars.json"

# A consecutive-failure backoff ceiling: 16× the initial window. The
# table rebuilds within minutes even when the embedder stays down, so
# recovery never needs a process restart (the FAQ latch's weakness).
_BACKOFF_MULTIPLIER_CAP = 16.0


@dataclass
class IntentExemplar:
    """One intent label with its paraphrase exemplars."""

    label: str
    texts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExemplarMatch:
    """Keep guest routing labels out of the support graph's Intent enum."""

    label: str
    confidence: float
    metadata: dict[str, Any]


def load_intent_exemplars(path: str | Path) -> list[IntentExemplar]:
    """Load exemplar entries from JSON, degrading to empty on failure.

    Missing files and malformed entries never raise: the recall layer
    is optional by contract, and a bad config must not take down chat.
    Labels that are not valid ``Intent`` values are skipped at load so
    a typo can never surface as a routing verdict.
    """
    file_path = Path(path)
    if not file_path.exists():
        logger.info("Intent exemplar file not found (%s); recall layer inactive", file_path)
        return []

    try:
        raw: list[dict[str, Any]] = json.loads(file_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Intent exemplar file unreadable (%s): %s; recall inactive", file_path, exc)
        return []

    entries: list[IntentExemplar] = []
    for index, item in enumerate(raw):
        try:
            label = str(item["label"])
            texts = [str(text) for text in item.get("texts", [])]
        except (KeyError, TypeError) as exc:
            logger.warning("Skipping malformed intent exemplar entry #%d: %s", index, exc)
            continue
        try:
            Intent(label)
        except ValueError:
            logger.warning("Skipping intent exemplar entry #%d: unknown label %r", index, label)
            continue
        texts = [text for text in texts if text.strip()]
        if label and texts:
            entries.append(IntentExemplar(label=label, texts=texts))

    total = sum(len(entry.texts) for entry in entries)
    logger.info("Loaded %d intent exemplar classes (%d texts)", len(entries), total)
    return entries


class IntentExemplarStore:
    """Cosine matcher over the intent exemplar table.

    The table is embedded lazily on first match (one bulk call) and kept
    for the process lifetime; match cost is a dot product per exemplar —
    microseconds at the curated scale (~hundreds of vectors).
    """

    def __init__(
        self,
        embedding_service: Any,
        entries: list[IntentExemplar],
        threshold: float = 0.82,
        margin: float = 0.06,
        retry_backoff_seconds: float = 30.0,
    ) -> None:
        self._embeddings = embedding_service
        self._entries = list(entries)
        self._threshold = threshold
        self._margin = margin
        self._retry_backoff_seconds = retry_backoff_seconds
        self._vectors: list[list[float]] | None = None
        self._vector_labels: list[str] = []
        self._lock = asyncio.Lock()
        self._consecutive_build_failures = 0
        self._next_build_retry_at = 0.0
        # An empty table can never match; skip all downstream work.
        self._disabled = not self._entries

    async def warmup(self) -> bool:
        if not self._disabled:
            await self._ensure_table()
        return bool(self._vectors)

    async def match(self, query: str) -> IntentResult | None:
        hit = await self.match_label(query)
        if hit is None:
            return None
        return IntentResult(Intent(hit.label), hit.confidence, hit.metadata)

    async def match_label(self, query: str) -> ExemplarMatch | None:
        """Return the recalled intent at/above threshold with margin, else None.

        ``None`` means "no verdict from this layer" — the caller falls
        through to the LLM leg exactly as before this layer existed.

        Polarity gate: embeddings cannot see negation — "不退款" and
        "退款" are near-identical in vector space, so a negated request
        scores HIGH against affirmative exemplars and no threshold or
        margin can catch it. A negation-shaped query therefore skips this
        layer entirely (zero embedder cost) and falls to the LLM leg,
        whose verdict the admission layer's negation rules then police.
        """
        if self._disabled or not query.strip():
            return None
        from app.services.intent.multi_intent import is_blocked_request

        if is_blocked_request(query):
            return None

        await self._ensure_table()
        if not self._vectors:
            return None

        try:
            query_vec = (await self._embeddings.embed([query])).embeddings[0]
        except Exception:  # noqa: BLE001 - availability over optimization
            logger.debug("Exemplar query embedding failed; treating as miss", exc_info=True)
            return None

        scored = [
            (label, _cosine(query_vec, vector))
            for label, vector in zip(self._vector_labels, self._vectors, strict=True)
        ]
        scored = [(label, score) for label, score in scored if score > -1.0]
        if not scored:
            return None
        # Margin competes LABELS, not paraphrases: duplicate texts within
        # one class share a vector, so a raw top-2 would always tie and
        # veto every verdict. Best score per label, then the class gap.
        label_scores: dict[str, float] = {}
        for label, score in scored:
            if score > label_scores.get(label, -1.0):
                label_scores[label] = score
        ranked = sorted(label_scores.items(), key=lambda pair: pair[1], reverse=True)
        top_label, top_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else -1.0
        if top_score < self._threshold or (top_score - runner_up) < self._margin:
            return None

        return ExemplarMatch(
            label=top_label,
            confidence=min(top_score, 1.0),
            metadata={
                "method": "vector_recall",
                "score": round(top_score, 4),
                "runner_up_score": round(runner_up, 4),
                "margin_gap": round(top_score - runner_up, 4),
                "threshold": self._threshold,
            },
        )

    async def _ensure_table(self) -> None:
        """Build the embedding table once; failures back off, never latch.

        While inside a backoff window this returns immediately without
        touching the embedder, so an outage costs the turn one in-memory
        check — not an embed call per request.
        """
        if self._vectors is not None or self._disabled:
            return
        if time.monotonic() < self._next_build_retry_at:
            return
        async with self._lock:
            if self._vectors is not None or self._disabled:
                return
            if time.monotonic() < self._next_build_retry_at:
                return
            texts: list[str] = []
            labels: list[str] = []
            for entry in self._entries:
                for text in entry.texts:
                    texts.append(text)
                    labels.append(entry.label)
            try:
                result = await self._embeddings.embed(texts)
                self._vector_labels = labels
                self._vectors = list(result.embeddings)
                self._consecutive_build_failures = 0
                self._next_build_retry_at = 0.0
                logger.info("Intent exemplar table embedded: %d vectors", len(self._vectors))
            except Exception:  # noqa: BLE001 - degradation, never chat failure
                self._consecutive_build_failures += 1
                window = min(
                    self._retry_backoff_seconds * (2 ** (self._consecutive_build_failures - 1)),
                    self._retry_backoff_seconds * _BACKOFF_MULTIPLIER_CAP,
                )
                self._next_build_retry_at = time.monotonic() + window
                logger.warning(
                    "Intent exemplar table embed failed (attempt %d); retrying in %.0fs",
                    self._consecutive_build_failures,
                    window,
                    exc_info=True,
                )


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return -1.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):  # unequal length returned -1.0 above
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return -1.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def create_intent_exemplar_store(
    embedding_service: Any,
    data_file: str | None = None,
    threshold: float = 0.82,
    margin: float = 0.06,
    retry_backoff_seconds: float = 30.0,
) -> IntentExemplarStore | None:
    """Build a store from config; None when there is nothing to recall.

    Returns None (rather than an empty store) when the file yields no
    entries so the hybrid detector skips the layer entirely.
    """
    path = Path(data_file) if data_file else DEFAULT_INTENT_EXEMPLAR_FILE
    entries = load_intent_exemplars(path)
    if not entries:
        return None
    return IntentExemplarStore(
        embedding_service=embedding_service,
        entries=entries,
        threshold=threshold,
        margin=margin,
        retry_backoff_seconds=retry_backoff_seconds,
    )
