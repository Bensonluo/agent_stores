"""
FastAPI application entry point.

This is the main application file that sets up the FastAPI app,
configures middleware, and includes all routers.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from importlib.metadata import version as package_version

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config.logging import logger
from app.config.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.

    Handles startup and shutdown events.
    """
    # Startup
    logger.info(
        "Starting RAG Chatbot",
        environment=settings.ENVIRONMENT,
        debug=settings.DEBUG,
    )

    app.state.chat_ready = False

    # Shared dialogue checkpointer (Postgres in production; MemorySaver
    # fallback keeps local dev and tests working).
    from app.services.dialogue.checkpointer import (
        create_checkpointer_manager_from_settings,
    )

    checkpointer_manager = create_checkpointer_manager_from_settings()
    checkpointer = await checkpointer_manager.start()

    # Initialize chat service
    try:
        from app.api.database import async_session_maker
        from app.api.v1.chat import initialize_chat_service

        async with async_session_maker() as db:
            await initialize_chat_service(db, checkpointer=checkpointer)
        if checkpointer_manager.degraded:
            # Required dependency silently substituted: chat serves,
            # but dialogue durability is gone — readiness is withheld
            # so orchestrators see a not-ready replica instead of one
            # that forgets conversations (review 2026-09-26, #12).
            logger.error("Dialogue checkpointer degraded to MemorySaver — readiness withheld")
        else:
            app.state.chat_ready = True
            logger.info("Chat service initialized successfully")
    except Exception as e:
        logger.warning("Failed to initialize chat service: %s", e)

    app.state.document_worker = None
    if settings.DOCUMENT_WORKER_ENABLED:
        from app.api.database import async_session_maker
        from app.api.v1.documents import build_ingestion_service
        from app.services.documents.jobs import DocumentJobService, run_document_worker

        app.state.document_worker = asyncio.create_task(
            run_document_worker(
                DocumentJobService(async_session_maker),
                build_ingestion_service,
                settings.DOCUMENT_WORKER_POLL_SECONDS,
            ),
            name="document-ingestion",
        )

    # Embedding initialization may take seconds. The semantic router
    # remains available while the worker loads the optional index.
    from app.services.intent.guest_funnel import close_guest_intent_funnel, get_guest_intent_funnel

    funnel = get_guest_intent_funnel()
    warmup = asyncio.create_task(funnel.warmup(), name="guest-intents") if funnel else None
    try:
        yield
    finally:
        if warmup is not None:
            warmup.cancel()
            with suppress(asyncio.CancelledError):
                await warmup
        await close_guest_intent_funnel(funnel)
    if hasattr(app.state, "demo_rooms"):
        await app.state.demo_rooms.close()
    logger.info("Shutting down RAG Chatbot")

    if app.state.document_worker is not None:
        app.state.document_worker.cancel()
        with suppress(asyncio.CancelledError):
            await app.state.document_worker

    # Stop the periodic tasks first — each polls the databases whose
    # pools close right after (a refresher mid-query against a closing
    # pool is shutdown-window noise at best).
    from app.services.handoff.containment_metrics import stop_containment_refresher

    stop_containment_refresher()

    from app.services.retrieval.keyword_refresh import stop_keyword_index_refresher

    stop_keyword_index_refresher()

    # Close the dialogue checkpointer's connection pool
    await checkpointer_manager.stop()

    from app.services.chat.coordination import close_session_coordinator

    await close_session_coordinator()

    # Close the shared rate-limit Redis connection
    from app.middleware.rate_limiter_redis import close_rate_limit_redis

    await close_rate_limit_redis()


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        FastAPI: Configured FastAPI application instance
    """
    app = FastAPI(
        title="Agent Store",
        description="A simulated shopping and customer support experience: product comparison, "
        "confirmed orders and payments, order lookup, and sourced policy answers.",
        version=package_version("rag-chatbot"),
        docs_url="/docs" if settings.DEBUG else None,
        redoc_url="/redoc" if settings.DEBUG else None,
        lifespan=lifespan,
    )
    app.state.chat_ready = False

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request ID middleware
    from app.middleware.request_id import RequestIDMiddleware

    app.add_middleware(RequestIDMiddleware)

    # Distributed rate limiting (Redis-backed sliding window, per-IP)
    if settings.RATE_LIMIT_ENABLED:
        from app.middleware.rate_limiter_redis import DistributedRateLimiterMiddleware

        app.add_middleware(
            DistributedRateLimiterMiddleware,
            requests_per_minute=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
            whitelist_paths=settings.RATE_LIMIT_WHITELIST_PATHS,
        )

    # Prometheus metrics middleware
    if settings.ENABLE_METRICS:
        from app.middleware.metrics import PrometheusMiddleware

        app.add_middleware(PrometheusMiddleware)

    # OpenTelemetry tracing
    if settings.ENABLE_TRACING:
        from app.middleware.tracing import setup_tracing

        setup_tracing(app=app, endpoint=settings.OTEL_ENDPOINT)

    # Include API v1 router
    from app.api.v1.router import api_router

    app.include_router(api_router, prefix=settings.API_PREFIX)
    if settings.MERCHANT_DEMO_ENABLED:
        from app.api.v1.merchant_demo import mount_demo

        mount_demo(app, settings.API_PREFIX)

    # Enrich the OpenAPI schema (tag metadata, servers, license, BearerAuth).
    # Title/description/version stay owned by the constructor above.
    from app.api.v1.openapi import setup_openapi

    setup_openapi(app)

    # Health check endpoint
    @app.get("/health")
    async def health_check() -> dict[str, str]:
        """Basic health check endpoint"""
        return {
            "status": "healthy",
            "service": "rag_chatbot",
            "environment": settings.ENVIRONMENT,
        }

    # response_model=None: the annotation mixes a dict branch with a
    # JSONResponse branch, which FastAPI cannot turn into a response
    # model — the documented escape hatch for Response-typed unions.
    @app.get("/ready", response_model=None)
    async def readiness_check() -> dict[str, str] | JSONResponse:
        """Report whether the demo chat graph finished initialization."""
        if not app.state.chat_ready:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "service": "rag_chatbot",
                    "chat": "not_initialized",
                },
            )
        return {
            "status": "ready",
            "service": "rag_chatbot",
            "chat": "initialized",
        }

    # Prometheus metrics endpoint
    if settings.ENABLE_METRICS:
        from app.middleware.metrics import metrics_endpoint

        app.add_route("/metrics", metrics_endpoint)

    # Root endpoint
    @app.get("/")
    async def root() -> dict[str, str]:
        """Root endpoint with API information"""
        return {
            "name": "RAG Chatbot API",
            "version": package_version("rag-chatbot"),
            "status": "running",
            "docs": "/docs" if settings.DEBUG else "disabled in production",
        }

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Global exception handler for unhandled exceptions"""
        logger.error(
            "Unhandled exception",
            path=request.url.path,
            method=request.method,
            error=str(exc),
            exc_info=exc,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "error": "SERVER_ERROR" if not settings.DEBUG else str(exc),
            },
        )

    return app


# Create application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
