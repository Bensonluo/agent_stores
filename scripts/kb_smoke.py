"""Post-deploy knowledge-base smoke check (read-only).

Builds the retrieval stack exactly as the API wires it and answers one fixed
question. Each leg is reported separately so a failure names the broken part:

* ``vector``      — the vector store answers a similarity query
* ``keyword``     — the BM25 leg holds published chunks
* ``published``   — evidence survives the publication guard

Why this exists: between 2026-11-14 and 2026-12-23 production answered every
knowledge question from an empty result set (unsupported Qdrant query route +
empty ``documents`` table) while ``/health`` stayed green.

Usage (inside the api container, no files needed on the host)::

    docker exec -i -w /home/appuser/app <api container> python - < scripts/kb_smoke.py

Exit status 0 only when all three legs return at least one hit.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

DEFAULT_QUESTION = "无理由退货时运费由谁承担"


def _component(name: str, hits: int, minimum: int = 1) -> dict[str, Any]:
    return {"leg": name, "hits": hits, "ok": hits >= minimum}


async def probe(question: str = DEFAULT_QUESTION) -> list[dict[str, Any]]:
    """Return one status row per retrieval leg. Never raises per leg."""
    from app.config.settings import settings
    from app.services.embeddings.factory import EmbeddingFactory
    from app.services.retrieval.factory import RetrievalFactory
    from app.services.retrieval.publication import PublicationGuard
    from app.services.retrieval.vector_base import VectorSearchRequest

    try:
        from app.api.database import async_session_maker
    except Exception:  # pragma: no cover - the API process always has it
        async_session_maker = None  # type: ignore[assignment]

    embedding_service = EmbeddingFactory.create_from_settings()
    vector_client = RetrievalFactory.create_vector_client(
        client_type="qdrant",
        url=settings.VECTOR_DB_URL,
        collection_name=settings.VECTOR_COLLECTION_NAME,
        api_key=settings.VECTOR_API_KEY,
        embedding_service=embedding_service,
    )
    guard = PublicationGuard(async_session_maker) if async_session_maker is not None else None
    hybrid = RetrievalFactory.create_hybrid_search(
        vector_client=vector_client, publication_guard=guard
    )
    request = VectorSearchRequest(query=question, top_k=5)
    rows: list[dict[str, Any]] = []

    try:
        rows.append(_component("vector", len(await vector_client.search(request))))
    except Exception as error:  # noqa: BLE001 - the row carries the verdict
        rows.append(
            {
                "leg": "vector",
                "hits": 0,
                "ok": False,
                "error": f"{type(error).__name__}: {error}"[:300],
            }
        )
    try:
        indexed = await RetrievalFactory.warm_keyword_index(hybrid, vector_client)
        found = await hybrid.keyword_search.search(request)
        rows.append(
            {
                "leg": "keyword",
                "indexed_chunks": indexed,
                "hits": len(found),
                "ok": indexed >= 1 and len(found) >= 1,
            }
        )
    except Exception as error:  # noqa: BLE001
        rows.append(
            {
                "leg": "keyword",
                "hits": 0,
                "ok": False,
                "error": f"{type(error).__name__}: {error}"[:300],
            }
        )
    try:
        rows.append(_component("published", len(await hybrid.search(request))))
    except Exception as error:  # noqa: BLE001
        rows.append(
            {
                "leg": "published",
                "hits": 0,
                "ok": False,
                "error": f"{type(error).__name__}: {error}"[:300],
            }
        )
    return rows


def verdict(rows: list[dict[str, Any]]) -> str | None:
    """Return a human-readable failure, or ``None`` when every leg passed."""
    failed = [row for row in rows if not row["ok"]]
    if not failed:
        return None
    hints = {
        "vector": "vector store unreachable or its query API is unsupported",
        "keyword": "no published chunks: re-seed the knowledge base",
        "published": "evidence is dropped by the publication guard: documents table mismatch",
    }
    return "; ".join(
        f"{row['leg']} leg failed ({row.get('hits', 0)} hits): "
        + " ".join(part for part in (hints.get(row["leg"], ""), row.get("error", "")) if part)
        for row in failed
    )


async def main() -> int:
    rows = await probe()
    for row in rows:
        print(f"kb_smoke {row}")
    failure = verdict(rows)
    if failure is None:
        print("KB SMOKE OK")
        return 0
    print(f"KB SMOKE FAILED: {failure}")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
