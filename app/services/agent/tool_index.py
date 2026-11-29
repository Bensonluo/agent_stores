"""Tool-selection index — recall layer for large tool libraries.

With a handful of tools the agent prompt carries every schema; past
~100 tools that both blows the context budget and degrades selection
(RAG-MCP: 13%→43% accuracy from retrieval alone in large toolsets).
This index is the recall stage of a two-stage selection: given the
user's message, return the ``top_k`` candidate tool names; the agent
loop then injects only those schemas for the model's final pick.

Two retrieval legs, fused with Reciprocal Rank Fusion:

- vector leg: one query embedding against the tool index (name +
  description + parameter names, embedded once per process);
- keyword leg: lexical overlap between query tokens (ASCII words +
  CJK bigrams) and each tool's index text — catches exact identifiers
  ("物流", "发票") that a cosine can blur.

Failure semantics mirror ``intent/exemplar_store.py``: a failed bulk
embed backs off exponentially and retries — never a permanent latch —
and every failure path returns ``[]``, which the caller treats as
"no verdict", falling back to full-schema injection. The layer is an
optimization, never a dependency.
"""

import asyncio
import logging
import math
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

# Standard RRF damping constant.
_RRF_K = 60

_BACKOFF_MULTIPLIER_CAP = 16.0

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> set[str]:
    """Lowercase ASCII/underscore words plus CJK character bigrams."""
    lowered = text.lower()
    tokens = set(_TOKEN_RE.findall(lowered))
    cjk = re.findall(r"[\u4e00-\u9fff]", lowered)
    tokens.update(f"{a}{b}" for a, b in zip(cjk, cjk[1:], strict=False))
    return tokens


def _index_text(tool: Any) -> str:
    """The searchable text for one tool: name + description + params."""
    schema = tool.parameters_schema or {}
    params = " ".join((schema.get("properties") or {}).keys())
    return f"{tool.name} {tool.description} {params}"


class ToolSelectionIndex:
    """RRF-fused recall over the registry's agent-reachable tools."""

    def __init__(
        self,
        embedding_service: Any,
        tool_registry: Any,
        *,
        top_k: int = 8,
        retry_backoff_seconds: float = 30.0,
    ) -> None:
        self._embeddings = embedding_service
        self._registry = tool_registry
        self._top_k = max(1, top_k)
        self._retry_backoff_seconds = retry_backoff_seconds
        self._tools: list[Any] = []
        self._vectors: list[list[float]] | None = None
        self._tool_tokens: list[set[str]] = []
        self._lock = asyncio.Lock()
        self._consecutive_build_failures = 0
        self._next_build_retry_at = 0.0

    async def select(self, query: str) -> list[str]:
        """Return up to ``top_k`` candidate tool names for the query.

        ``[]`` means "no verdict from this layer" — the caller falls
        back to full-schema injection exactly as before this existed.
        """
        if not query.strip():
            return []
        await self._ensure_table()
        if not self._vectors:
            return []

        query_tokens = _tokenize(query)
        keyword_ranked = self._keyword_leg(query_tokens)
        try:
            query_vec = (await self._embeddings.embed([query])).embeddings[0]
        except Exception:  # noqa: BLE001 - optimization, never a dependency
            logger.debug("Tool-selection query embed failed; keyword leg only", exc_info=True)
            query_vec = None
        vector_ranked = self._vector_leg(query_vec)

        fused = _rrf_fuse([keyword_ranked, vector_ranked])
        return [name for name, _ in fused[: self._top_k]]

    async def _ensure_table(self) -> None:
        """Build the tool text index once; failures back off, never latch."""
        if self._vectors is not None:
            return
        if time.monotonic() < self._next_build_retry_at:
            return
        async with self._lock:
            if self._vectors is not None or time.monotonic() < self._next_build_retry_at:
                return
            self._tools = [
                tool for tool in self._registry.exportable_tools() if tool.parameters_schema
            ]
            if not self._tools:
                self._vectors = []
                return
            texts = [_index_text(tool) for tool in self._tools]
            self._tool_tokens = [_tokenize(text) for text in texts]
            try:
                result = await self._embeddings.embed(texts)
                self._vectors = list(result.embeddings)
                self._consecutive_build_failures = 0
                self._next_build_retry_at = 0.0
                logger.info("Tool-selection index embedded: %d tools", len(self._vectors))
            except Exception:  # noqa: BLE001 - degradation, never chat failure
                self._consecutive_build_failures += 1
                window = min(
                    self._retry_backoff_seconds * (2 ** (self._consecutive_build_failures - 1)),
                    self._retry_backoff_seconds * _BACKOFF_MULTIPLIER_CAP,
                )
                self._next_build_retry_at = time.monotonic() + window
                logger.warning(
                    "Tool-selection index embed failed (attempt %d); retrying in %.0fs",
                    self._consecutive_build_failures,
                    window,
                    exc_info=True,
                )

    def _keyword_leg(self, query_tokens: set[str]) -> list[tuple[str, float]]:
        """Lexical-overlap ranking; identifier-exact, embedding-free."""
        scored: list[tuple[str, float]] = []
        if query_tokens:
            for tool, tool_tokens in zip(self._tools, self._tool_tokens, strict=True):
                overlap = len(query_tokens & tool_tokens)
                scored.append((tool.name, overlap / math.sqrt(len(query_tokens))))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def _vector_leg(self, query_vec: list[float] | None) -> list[tuple[str, float]]:
        """Cosine ranking when the query embedding is available."""
        if query_vec is None or not self._vectors:
            return []
        scored = [
            (tool.name, _cosine(query_vec, vector))
            for tool, vector in zip(self._tools, self._vectors, strict=True)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


def _rrf_fuse(rankings: list[list[tuple[str, float]]]) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over the legs, best first."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for position, (name, _score) in enumerate(ranking, start=1):
            fused[name] = fused.get(name, 0.0) + 1.0 / (_RRF_K + position)
    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return -1.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return -1.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
