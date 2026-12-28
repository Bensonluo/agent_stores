"""
API router aggregation for v1 endpoints.

Combines all v1 routers into a single router for inclusion in the main app.
"""

from fastapi import APIRouter

from app.api.v1 import (
    analytics,
    auth,
    chat,
    commerce_admin,
    documents,
    feedback,
    guest,
    handoff,
    merchant,
    sessions,
)

api_router = APIRouter()

api_router.include_router(merchant.router)
api_router.include_router(auth.router)
api_router.include_router(sessions.router)
api_router.include_router(documents.router)
api_router.include_router(chat.router)
api_router.include_router(feedback.router)
api_router.include_router(guest.router)
api_router.include_router(handoff.router)
api_router.include_router(analytics.router)
api_router.include_router(commerce_admin.router)

# Conditionally include graph router when GraphRAG is enabled
try:
    from app.config.settings import get_settings

    settings = get_settings()
    if settings.GRAPH_RAG_ENABLED:
        from app.api.v1 import graph

        api_router.include_router(graph.router)
except Exception:
    pass
