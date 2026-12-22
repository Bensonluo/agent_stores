"""
Hybrid search service combining vector and keyword search.

Implements Reciprocal Rank Fusion (RRF) to combine results from
vector similarity search and keyword-based search.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from app.core.exceptions import ValidationError
from app.services.retrieval.vector_base import (
    SearchResult,
    VectorClient,
    VectorClientError,
    VectorSearchRequest,
)

if TYPE_CHECKING:
    from app.services.retrieval.publication import PublicationGuard

logger = logging.getLogger(__name__)

# Okapi BM25 parameters — Robertson-Sparck Jones IDF with saturated TF
# and length normalization (the rank_bm25 defaults). Exposed at module
# level so tests and tuners can reference one source of truth.
BM25_K1 = 1.5
BM25_B = 0.75

# Character classes for keyword tokenization. CJK text has no word
# boundaries, so contiguous CJK runs are indexed as character bigrams
# (the Elasticsearch cjk_bigram baseline); ASCII runs stay whole words.
_CJK_CLASS = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK_RUN = re.compile(rf"[{_CJK_CLASS}]+")
_TOKEN_RUN = re.compile(rf"([{_CJK_CLASS}]+)|([a-z0-9]+)")


def _matches_metadata_filters(doc: dict[str, Any], filters: dict[str, Any]) -> bool:
    """
    Check a keyword-index doc against metadata filters.

    A doc matches when every filter key is present in its metadata and
    equals the filter value; list-valued metadata (e.g. tags) matches on
    membership. Docs without metadata never match a filtered request.
    """
    metadata = doc.get("metadata") or {}
    for key, value in filters.items():
        field = metadata.get(key)
        if isinstance(field, list):
            if value not in field:
                return False
        elif field != value:
            return False
    return True


class KeywordSearch:
    """
    Simple keyword-based search implementation.

    Uses BM25-style ranking based on term frequency.
    """

    def __init__(self) -> None:
        """Initialize keyword search."""
        self.documents: dict[str, dict[str, Any]] = {}
        self.document_terms: dict[str, Counter[str]] = {}

    async def add_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> None:
        """
        Add documents to keyword search index.

        Args:
            documents: List of dicts with 'id' and 'content' keys
        """
        for doc in documents:
            doc_id = doc["id"]
            content = doc["content"]
            self.documents[doc_id] = doc
            self.document_terms[doc_id] = self._extract_terms(content)

    async def rebuild(
        self,
        documents: list[dict[str, Any]],
    ) -> None:
        """
        Replace the whole index state from a document snapshot.

        Unlike add_documents (upsert only), rebuild drops ids absent
        from the snapshot — the periodic refresh relies on this to
        expire deleted chunks. State is built fully before being
        assigned, so a concurrent search never sees a partial index.

        Args:
            documents: Full corpus snapshot with 'id' and 'content'
        """
        new_documents = {doc["id"]: doc for doc in documents}
        new_terms = {
            doc_id: self._extract_terms(doc["content"]) for doc_id, doc in new_documents.items()
        }
        self.documents = new_documents
        self.document_terms = new_terms

    async def remove_document(self, document_id: str) -> int:
        """
        Drop every chunk of one document from the index.

        The delete-time synchronous purge: without it the periodic
        rebuild is the only expiry, and for up to one refresh interval
        a deleted document stays recallable by keyword after the
        vector leg and the KB epoch already moved on — a stale hit
        then gets cached under the new epoch and outlives the index
        window (review 2026-09-26, #7).

        Args:
            document_id: Document whose chunks to drop

        Returns:
            int: Number of chunks removed
        """
        doomed = [
            chunk_id
            for chunk_id, chunk in self.documents.items()
            if (chunk.get("metadata") or {}).get("document_id") == document_id
        ]
        for chunk_id in doomed:
            self.documents.pop(chunk_id, None)
            self.document_terms.pop(chunk_id, None)
        return len(doomed)

    def _result(self, chunk_id: str, score: float) -> SearchResult:
        chunk = self.documents[chunk_id]
        metadata = {**(chunk.get("metadata") or {}), "chunk_id": chunk_id}
        return SearchResult(
            document_id=str(metadata.get("document_id") or chunk_id),
            content=chunk["content"],
            score=score,
            metadata=metadata,
        )

    async def search(
        self,
        request: VectorSearchRequest,
    ) -> list[SearchResult]:
        """
        Search documents by keyword matching.

        Args:
            request: Search request

        Returns:
            List[SearchResult]: Ranked search results
        """
        # Metadata filters apply before ranking: a doc outside the filter
        # set must not compete for top_k slots even when it matches terms.
        doc_ids: list[str] = list(self.documents)
        if request.filters:
            doc_ids = [
                doc_id
                for doc_id in doc_ids
                if _matches_metadata_filters(self.documents[doc_id], request.filters)
            ]

        if not request.query.strip():
            # Return all (filtered) documents with zero score for empty query
            return [self._result(doc_id, 0.0) for doc_id in doc_ids]

        # Extract query terms
        query_terms = self._extract_terms(request.query)

        # Corpus statistics the BM25 formula needs, computed once per
        # query. The KB corpus is chunk-sized, so a per-query scan is
        # cheap; IDF stays corpus-wide even when metadata filters
        # narrow the candidate set.
        n_docs = len(self.documents)
        doc_frequency: Counter[str] = Counter()
        total_len = 0
        for terms in self.document_terms.values():
            for term in terms:
                doc_frequency[term] += 1
            total_len += sum(terms.values())
        avg_doc_len = total_len / n_docs if n_docs else 0.0

        # Score each document
        scores = []
        for doc_id in doc_ids:
            score = self._compute_bm25_score(
                query_terms,
                self.document_terms[doc_id],
                doc_frequency,
                n_docs,
                avg_doc_len,
            )
            if score > 0:
                scores.append(self._result(doc_id, score))

        # Sort by score (descending)
        scores.sort(key=lambda x: x.score, reverse=True)

        # Apply top_k limit
        return scores[: request.top_k]

    def _extract_terms(self, text: str) -> Counter[str]:
        """
        Extract search terms from text.

        ASCII word runs become lowercase word tokens. Contiguous CJK
        runs have no word boundaries, so they are indexed as character
        bigrams (a lone CJK char stays a unigram) — the standard
        dependency-free baseline for CJK keyword retrieval, and the
        only way a sub-phrase query like 无理由退货 can intersect a
        document that contains it (review 2026-09-26, #6).

        Args:
            text: Input text

        Returns:
            Counter[str]: Term frequencies of lowercase tokens
        """
        terms: Counter[str] = Counter()
        for run in _TOKEN_RUN.findall(text.lower()):
            # findall with two capture groups yields (cjk, ascii) pairs
            # where exactly one side is populated.
            token = run[0] or run[1]
            if not _CJK_RUN.fullmatch(token):
                terms[token] += 1
                continue
            if len(token) == 1:
                terms[token] += 1
                continue
            for i in range(len(token) - 1):
                terms[token[i : i + 2]] += 1
        return terms

    def _compute_bm25_score(
        self,
        query_terms: Counter[str],
        doc_terms: Counter[str],
        doc_frequency: Counter[str],
        n_docs: int,
        avg_doc_len: float,
    ) -> float:
        """
        Compute Okapi BM25 score for one document.

        Robertson-Sparck Jones IDF (always positive), saturated term
        frequency, and document-length normalization — the previous
        implementation was a set-intersection ratio that ignored all
        three, so a term in every document counted as much as a term
        in one (review 2026-09-26, #6).

        Args:
            query_terms: Query term frequencies
            doc_terms: This document's term frequencies
            doc_frequency: Corpus-wide number of documents per term
            n_docs: Number of indexed documents
            avg_doc_len: Average document length in tokens

        Returns:
            float: BM25 score (0.0 when nothing matches)
        """
        if not query_terms or not doc_terms or avg_doc_len <= 0:
            return 0.0

        doc_len = sum(doc_terms.values())
        score = 0.0
        for term in query_terms:
            tf = doc_terms.get(term, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - doc_frequency[term] + 0.5) / (doc_frequency[term] + 0.5))
            score += (
                idf
                * (tf * (BM25_K1 + 1.0))
                / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len / avg_doc_len))
            )
        return score


class HybridSearchService:
    """
    Hybrid search service combining vector and keyword search.

    Uses Reciprocal Rank Fusion (RRF) to combine rankings from
    vector similarity search and keyword-based search.
    """

    def __init__(
        self,
        vector_client: VectorClient,
        keyword_search: KeywordSearch,
        vector_weight: float = 0.5,
        publication_guard: PublicationGuard | None = None,
    ) -> None:
        """
        Initialize hybrid search service.

        Args:
            vector_client: Vector search client
            keyword_search: Keyword search instance
            vector_weight: Weight for vector search (0.0-1.0)

        Raises:
            ValidationError: If weights don't sum to 1.0
        """
        keyword_weight = 1.0 - vector_weight

        if not (0.0 <= vector_weight <= 1.0):
            raise ValidationError(f"vector_weight must be between 0.0 and 1.0, got {vector_weight}")

        self.publication_guard = publication_guard
        self.vector_client = vector_client
        self.keyword_search = keyword_search
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        self.keyword_index_lock = asyncio.Lock()
        self.keyword_epoch: str | None = None
        self.ensure_keyword_fresh: Callable[[], Awaitable[bool]] | None = None

    async def search(
        self,
        request: VectorSearchRequest,
    ) -> list[SearchResult]:
        """
        Perform hybrid search combining vector and keyword results.

        Args:
            request: Search request

        Returns:
            List[SearchResult]: Combined and reranked results

        Raises:
            VectorClientError: If both search methods fail
        """
        # Server-side ACL enforcement point (review 2026-09-26 #1): the
        # caller's scope is folded into the filters once, here, so every
        # leg dispatched below searches under it — no leg can be asked
        # without the scope applied, and a business filter key can never
        # override it (ACL wins on collision).
        request = request.with_merged_filters()
        delivery_top_k = request.top_k
        if self.publication_guard is not None:
            from app.config.settings import settings

            # Bound candidate acquisition by the requested/configured pool,
            # then filter before ranking. Failed new revisions must not fill
            # every delivery slot while a published hit sits just below them.
            request = replace(request, top_k=max(request.top_k, settings.RETRIEVAL_CANDIDATE_POOL))

        vector_results = []
        keyword_results = []
        vector_failed = False
        keyword_failed = False

        # Try vector search; log and continue with keyword-only
        try:
            vector_results = await self.vector_client.search(request)
        except Exception:
            # A whole retrieval leg is down: this is the 2026-11-14 outage shape
            # (unsupported /points/query on Qdrant 1.7.4), not a transient blip.
            logger.error("Vector search leg failed", exc_info=True)
            vector_results = []
            vector_failed = True

        # Try keyword search; log and continue with vector-only
        try:
            if self.ensure_keyword_fresh is None or await self.ensure_keyword_fresh():
                keyword_results = await self.keyword_search.search(request)
        except Exception:
            logger.error("Keyword search leg failed", exc_info=True)
            keyword_results = []
            keyword_failed = True

        # Only a real failure on every leg is an outage. Both legs
        # succeeding with zero hits is an honest empty knowledge base
        # and must flow through as "no evidence", not a service error
        # (fresh-stack regression, root-caused 2026-11-13).
        if vector_failed and keyword_failed:
            raise VectorClientError("Both vector and keyword search failed")

        if self.publication_guard is not None:
            # One publication snapshot covers both legs. Do not catch policy
            # failures here: keyword fallback cannot turn unknown into evidence.
            approved = await self.publication_guard.filter_results(
                [*vector_results, *keyword_results]
            )
            approved_ids = {id(result) for result in approved}
            raw_hits = len(vector_results) + len(keyword_results)
            if raw_hits and not approved:
                # Evidence exists in the stores but none of it maps to a
                # published document row (the 2026-12 empty-documents-table shape).
                logger.error(
                    "Publication guard dropped all %d retrieval hits; the documents/"
                    "document_versions tables likely do not match the vector store",
                    raw_hits,
                )
            vector_results = [result for result in vector_results if id(result) in approved_ids]
            keyword_results = [result for result in keyword_results if id(result) in approved_ids]

        # Combine results using RRF
        combined = self._reciprocal_rank_fusion(
            vector_results,
            keyword_results,
        )

        # Apply top_k limit
        return combined[:delivery_top_k]

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[SearchResult],
        keyword_results: list[SearchResult],
        k: int = 60,
    ) -> list[SearchResult]:
        """
        Combine rankings using Reciprocal Rank Fusion (RRF).

        RRF formula: score = sum(1 / (k + rank))

        Args:
            vector_results: Vector search results
            keyword_results: Keyword search results
            k: RRF constant (default: 60)

        Returns:
            List[SearchResult]: Fused and reranked results
        """
        # Accumulate RRF scores
        scores: dict[str, float] = defaultdict(float)
        doc_data: dict[str, dict[str, Any]] = {}

        # Process vector results
        for rank, result in enumerate(vector_results, start=1):
            doc_id = str((result.metadata or {}).get("chunk_id") or result.document_id)
            rrf_score = 1.0 / (k + rank)
            scores[doc_id] += self.vector_weight * rrf_score

            # Store document data
            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "document_id": result.document_id,
                    "content": result.content,
                    "metadata": result.metadata or {},
                    "vector_score": result.score,
                    "keyword_score": 0.0,
                }

        # Process keyword results
        for rank, result in enumerate(keyword_results, start=1):
            doc_id = str((result.metadata or {}).get("chunk_id") or result.document_id)
            rrf_score = 1.0 / (k + rank)
            scores[doc_id] += self.keyword_weight * rrf_score

            # Store or update document data
            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "document_id": result.document_id,
                    "content": result.content,
                    "metadata": result.metadata or {},
                    "vector_score": 0.0,
                    "keyword_score": result.score,
                }
            else:
                doc_data[doc_id]["keyword_score"] = result.score

        # Build final results
        fused_results = []
        for doc_id, score in scores.items():
            data = doc_data[doc_id]

            # Store individual scores in metadata
            metadata = data["metadata"].copy() if data["metadata"] else {}
            metadata["vector_score"] = data["vector_score"]
            metadata["keyword_score"] = data["keyword_score"]
            metadata["rrf_score"] = score

            result = SearchResult(
                document_id=data["document_id"],
                content=data["content"],
                score=score,
                metadata=metadata,
            )
            fused_results.append(result)

        # Sort by RRF score (descending)
        fused_results.sort(key=lambda x: x.score, reverse=True)

        return fused_results
