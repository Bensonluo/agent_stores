"""Publish two public simulated-store policy documents to the isolated dev stack."""

import asyncio
import os
from urllib.parse import urlsplit

import httpx
from sqlalchemy import select

from app.api.database import async_session_maker, close_db
from app.models.database.document import Document
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS
from scripts.document_import import ImportDocument, ingest_documents


def require_isolated_stack() -> None:
    """Refuse to run if the data or commerce services are not our dev stack."""
    hosts = {
        'DATABASE_URL': 'postgres',
        'DIALOGUE_CHECKPOINTER_DB_URL': 'postgres',
        'REDIS_URL': 'redis',
        'VECTOR_DB_URL': 'qdrant',
        'NEO4J_URI': 'neo4j',
        'COMMERCE_PROVIDER_URL': 'commerce-provider',
    }
    if os.environ.get('ENVIRONMENT') != 'development':
        raise SystemExit('Refusing to seed outside the isolated development stack.')
    if os.environ.get('COMMERCE_EXTERNAL_PROVIDER_URL'):
        raise SystemExit('Refusing to seed with an additional commerce provider.')
    for key, expected in hosts.items():
        if urlsplit(os.environ.get(key, '')).hostname != expected:
            raise SystemExit(f'Refusing to seed: {key} is not the isolated service.')


async def main() -> None:
    require_isolated_stack()
    documents = [
        ImportDocument(
            document_id=f'visitor_dev_returns_policy_{lang}',
            title=title,
            content=GUEST_FAQ_ANSWERS[key],
            # Changing the isolated vector collection requires a new retained
            # revision; regular repeat runs still deduplicate this source.
            metadata={'lang': lang, 'topic': 'returns_policy', 'synthetic': True, 'dev_corpus_revision': 2},
        )
        for lang, key, title in (
            ('zh', 'returns_policy', '模拟商店退货政策'),
            ('en', 'returns_policy_en', 'Simulated Store Return Policy'),
        )
    ]
    revisions = await ingest_documents(documents, graph_enabled=False)
    try:
        async with async_session_maker() as session:
            for revision in revisions:
                active = await session.scalar(
                    select(Document).where(Document.external_doc_id == revision['document_id'])
                )
                if (revision['status'] != 'indexed' or active is None or not active.is_active
                        or active.active_version_id != revision['version_id']):
                    raise RuntimeError('A simulated policy document is not indexed and active.')
    finally:
        await close_db()
    # A retained active revision can outlive a separately replaced vector
    # volume. Do not report success unless its indexed chunks are present.
    collection = os.environ.get('VECTOR_COLLECTION_NAME', 'documents')
    async with httpx.AsyncClient(base_url=os.environ['VECTOR_DB_URL'], timeout=10) as client:
        for revision in revisions:
            response = await client.post(
                f'/collections/{collection}/points/count',
                json={'filter': {'must': [{'key': 'metadata.version_id',
                                           'match': {'value': revision['version_id']}}]}, 'exact': True},
            )
            response.raise_for_status()
            if response.json().get('result', {}).get('count', 0) < 1:
                raise RuntimeError('Active policy revision has no chunks in the current vector collection.')
    print(f'Published and verified {len(revisions)} simulated policy documents.')


if __name__ == '__main__':
    asyncio.run(main())
