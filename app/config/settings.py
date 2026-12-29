"""
Application settings using Pydantic settings for environment-based configuration.

All settings are loaded from environment variables with sensible defaults.
"""

import os
import re
import secrets
from functools import lru_cache
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""

    # Application
    ENVIRONMENT: str = Field(
        default="development", description="Environment name (development/production)"
    )
    DEBUG: bool = Field(default=True, description="Debug mode")
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")

    # API
    API_HOST: str = Field(default="0.0.0.0", description="API host")
    API_PORT: int = Field(default=8000, description="API port")
    API_PREFIX: str = Field(default="/api/v1", description="API route prefix")
    CORS_ORIGINS: list[str] = Field(
        default=["http://localhost:3000", "http://localhost:8000"],
        description="CORS allowed origins",
    )

    # Database
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/rag_chatbot",
        description="Database connection URL",
    )
    DATABASE_POOL_SIZE: int = Field(default=20, description="Database connection pool size")
    DATABASE_MAX_OVERFLOW: int = Field(
        default=10, description="Database connection pool max overflow"
    )
    DIALOGUE_CHECKPOINTER_TYPE: str = Field(
        default="postgres",
        description="Dialogue checkpointer backend: memory | postgres (shared across replicas)",
    )
    DIALOGUE_CHECKPOINTER_DB_URL: str | None = Field(
        default=None,
        description="Postgres URL for the dialogue checkpointer (defaults to DATABASE_URL)",
    )

    # Redis
    REDIS_URL: str = Field(default="redis://localhost:6379/0", description="Redis connection URL")
    REDIS_CACHE_TTL: int = Field(default=3600, description="Redis cache TTL in seconds")

    # Rate Limiting (distributed, Redis-backed)
    RATE_LIMIT_ENABLED: bool = Field(
        default=True, description="Enable global rate limiting middleware"
    )
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = Field(
        default=120, description="Requests allowed per client IP per window"
    )
    RATE_LIMIT_WINDOW_SECONDS: int = Field(default=60, description="Sliding window size in seconds")
    RATE_LIMIT_REDIS_URL: str | None = Field(
        default=None, description="Dedicated Redis URL for rate limiting; defaults to REDIS_URL"
    )
    RATE_LIMIT_WHITELIST_PATHS: list[str] = Field(
        default_factory=lambda: ["/health", "/ready", "/metrics"],
        description="Paths excluded from rate limiting",
    )
    CHAT_RATE_LIMIT_REQUESTS_PER_MINUTE: int = Field(
        default=30,
        description=(
            "Per-IP budget for LLM-backed chat endpoints. Page bootstrap does "
            "not consume this budget; 30/min leaves room for several active "
            "visitors behind one shared exit IP."
        ),
    )

    CHAT_SYSTEM_PROMPT: str = Field(
        default="",
        description="Override persona system prompt for chat generators (empty = built-in CS persona)",
    )
    # Prompt-variant A/B + shadow. Empty path = single built-in persona,
    # today's behaviour. With a file, the persona for a turn is chosen by
    # a stable hash of the session (same session, same variant, every
    # turn); shadow variants run as a side call that is counted, never
    # served. See docs for the JSON shape.
    PROMPT_VARIANTS_FILE: str = Field(
        default="",
        description="Path to the prompt-variant registry JSON; empty = no experiments",
    )
    CHAT_LLM_CALL_BUDGET: int = Field(
        default=30,
        description="Hard cap on LLM calls per chat request (0 disables). "
        "A full minting journey is call-heavy: route + up to 6 agent "
        "rounds + re-search + summary + fact extraction easily passes 8, "
        "which turned first-time mints into fallback apologies. 30 fits "
        "the minting tail with headroom while still capping runaway turns.",
    )
    CHAT_LLM_LIGHT_MODEL: str | None = Field(
        default=None,
        description=(
            "Model for the light classification tier (intent/slots/rerank/"
            "handoff/summaries). Same provider as the primary; unset keeps "
            "a single tier (light consumers use the primary model)."
        ),
    )
    INTENT_LLM_PROVIDER: Literal["light", "kimi"] = Field(
        default="light",
        description=(
            "Intent-only LLM source: light follows the shared classification "
            "tier; kimi uses KIMI_INTENT_MODEL with KIMI_API_KEY."
        ),
    )
    CHAT_SUMMARY_THRESHOLD: int = Field(
        default=20, description="Messages before the first session summary on the chat path"
    )
    CHAT_SUMMARY_INTERVAL: int = Field(
        default=10, description="Messages between subsequent session summaries"
    )
    USER_FACT_EXTRACTION_ENABLED: bool = Field(
        default=True,
        description="Extract cross-session user facts from durable turns (Phase B memory)",
    )
    USER_FACT_EXTRACTION_THRESHOLD: int = Field(
        default=12, description="Messages before the first user-fact extraction pass"
    )
    USER_FACT_EXTRACTION_INTERVAL: int = Field(
        default=20, description="Messages between subsequent extraction passes"
    )
    USER_FACT_RECALL_ENABLED: bool = Field(
        default=True,
        description="Inject the user's cross-session facts into generation prompts (Phase B read side)",
    )
    USER_FACT_RECALL_CACHE_TTL_SECONDS: float = Field(
        default=60.0,
        ge=0,
        description=(
            "Per-worker TTL for user-facts recall caching; 0 disables caching. "
            "Facts are slow-stale (extraction runs every "
            "USER_FACT_EXTRACTION_INTERVAL turns), so 60s trades bounded "
            "staleness for the bulk of per-turn store reads at scale"
        ),
    )
    CHAT_STREAM_MAX_SECONDS: float = Field(
        default=120.0,
        description="Total budget for one SSE chat stream before it is cut off",
    )
    CHAT_TRACE_STREAM_ENABLED: bool = Field(
        default=True,
        description=(
            "Multiplex pipeline trace events (stage timing, retrieval hits, "
            "claim-gate verdicts) onto the chat SSE stream as named "
            "'event: trace' frames for the live execution-chain demo panel. "
            "EventSource consumers listening only to 'message' never see "
            "them; set False for a pure-content stream"
        ),
    )
    CHAT_ANSWER_CACHE_ENABLED: bool = Field(
        default=True,
        description=(
            "L0 exact-match answer cache: a stateless grounded turn is "
            "replayed in ~5ms instead of re-running intent→retrieval→"
            "generation. Keyed on normalized message + KB epoch + model "
            "+ persona, so any document mutation invalidates every "
            "entry wholesale. Cached answers still re-run the claim "
            "gate and output guardrail on every serve"
        ),
    )
    CHAT_ANSWER_CACHE_TTL_SECONDS: int = Field(
        default=86400,
        ge=1,
        description="Per-entry TTL for L0 answer-cache entries (seconds)",
    )
    CHAT_ANSWER_CACHE_MAX_RESPONSE_CHARS: int = Field(
        default=4000,
        ge=1,
        description="Responses longer than this are not cached (bounds Redis memory per entry)",
    )
    SEMANTIC_CACHE_ENABLED: bool = Field(
        default=True,
        description=(
            "L1 semantic answer cache (docs/cache-layering-plan.md): near-duplicate "
            "smalltalk turns replay a cached direct-tier answer. Only the "
            "greeting/chitchat allowlist is ever cached, writes are anonymous-only, "
            "and every hit re-runs the claim gate and output guardrail — the "
            "service is fail-open end to end"
        ),
    )
    SEMANTIC_CACHE_SIMILARITY_THRESHOLD: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description="Cosine similarity required for a semantic-cache hit",
    )
    SEMANTIC_CACHE_TTL_SECONDS: int = Field(
        default=3600,
        ge=1,
        description="Namespace TTL for semantic-cache entries, renewed on each write",
    )
    SEMANTIC_CACHE_MAX_ENTRIES: int = Field(
        default=256,
        ge=1,
        description="Entry cap: full store refuses new writes (bounds scan cost and memory)",
    )
    SEMANTIC_CACHE_SERVED_INTENTS: str = Field(
        default="greeting,chitchat,general_knowledge",
        description=(
            "Comma-separated intent allowlist — only these intents are cached "
            "(policy/RAG answers are L0-exact-only; semantic nearness across "
            "paraphrased policy questions is the plan's highest-risk layer; "
            "general_knowledge bodies are source-free like smalltalk and the "
            "disclaimer prefix is prepended per-serve, never cached)"
        ),
    )
    RETRIEVAL_CACHE_ENABLED: bool = Field(
        default=True,
        description=(
            "L2 retrieval-result cache (docs/cache-layering-plan.md): identical "
            "(query, filters) pairs within one KB epoch replay the cached doc "
            "set instead of re-running the Qdrant+BM25 legs — protects Qdrant "
            "under repeated traffic. Fail-open end to end"
        ),
    )
    RETRIEVAL_CACHE_TTL_SECONDS: int = Field(
        default=300,
        ge=1,
        description=(
            "Per-entry TTL for L2 retrieval results; 300s matches the BM25 "
            "rebuild cadence so staleness is bounded by index freshness"
        ),
    )
    CONFIRMATION_TTL_SECONDS: int = Field(
        default=900,
        ge=0,
        description=(
            "Expiry for staged irreversible-action confirmations: a staged "
            "refund/return older than this is discarded when the user "
            "confirms instead of executing. 0 disables expiry (legacy "
            "behavior)"
        ),
    )
    RETRIEVAL_CACHE_MAX_ENTRIES: int = Field(
        default=512,
        ge=1,
        description="Entry cap per KB epoch: full store refuses writes (bounds scan cost and memory)",
    )
    HANDOFF_SLA_WAIT_SECONDS: float = Field(
        default=30.0,
        gt=0,
        description=(
            "Target human-handoff queue wait before a ticket counts as an SLA breach "
            "(GB/T 47746—2026 转人工时效要求; HollyCRM industry target <30s)"
        ),
    )
    KEYWORD_INDEX_WARMUP_ENABLED: bool = Field(
        default=True,
        description="Warm the BM25 leg from the vector corpus at service init",
    )
    KEYWORD_INDEX_REFRESH_SECONDS: float = Field(
        default=300.0,
        description="Interval for the periodic BM25 rebuild from the vector store (0 disables)",
    )
    QUERY_REWRITE_ENABLED: bool = Field(
        default=True,
        description=(
            "Condense follow-up questions into standalone retrieval queries "
            "using recent history (adds one light LLM call per retrieval turn)"
        ),
    )
    CONTAINMENT_STATS_REFRESH_SECONDS: float = Field(
        default=300.0,
        description=(
            "Interval for the periodic containment KPI bridge (repo aggregate → "
            "Prometheus Gauge; 0 disables)"
        ),
    )
    CONTAINMENT_STATS_WINDOW_DAYS: int = Field(
        default=7,
        description="Rolling window (days) for the session-level containment rate",
    )

    # Vector DB Service (external)
    VECTOR_DB_URL: str = Field(
        default="http://localhost:6333", description="Vector database service URL"
    )
    VECTOR_COLLECTION_NAME: str = Field(default="documents", description="Vector collection name")
    VECTOR_API_KEY: str | None = Field(default=None, description="Vector database API key")

    # LLM Providers
    OPENAI_API_KEY: str | None = Field(default=None, description="OpenAI API key")
    OPENAI_MODEL: str = Field(default="gpt-4-turbo-preview", description="OpenAI model name")
    OPENAI_EMBEDDING_MODEL: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model"
    )
    # OpenAI-compatible endpoints (MiniMax, DeepSeek, vLLM, ...): set the
    # provider's OpenAI-compatible base URL and reuse the openai client.
    OPENAI_BASE_URL: str | None = Field(
        default=None, description="Base URL for an OpenAI-compatible API"
    )

    ANTHROPIC_API_KEY: str | None = Field(default=None, description="Anthropic API key")
    ANTHROPIC_MODEL: str = Field(
        default="claude-3-opus-20240229", description="Anthropic model name"
    )

    GLM_API_KEY: str | None = Field(default=None, description="Zhipu AI GLM API key")
    GLM_MODEL: str = Field(default="glm-5.3-flash", description="GLM model name")
    INTENT_GLM_MODEL: str | None = Field(
        default=None,
        description="Optional intent-only GLM model; shares GLM_API_KEY and GLM_BASE_URL",
    )
    GLM_LIGHT_MODEL: str = Field(
        default="glm-5.3",
        description="GLM fallback model for the MiniMax-led light (classification) tier",
    )
    GLM_FALLBACK_API_KEY: str | None = Field(
        default=None,
        description=(
            "Optional second GLM API key (e.g. a fresh Coding Plan) appended "
            "as the last resort of the resilient chains; shares GLM_BASE_URL "
            "and the per-tier GLM models"
        ),
    )
    GLM_BASE_URL: str = Field(
        default="https://open.bigmodel.cn/api/coding/paas/v4/",
        description=(
            "Zhipu GLM OpenAI-compatible endpoint. Default is the Coding "
            "Plan endpoint — a deliberate choice: the Coding Plan is the "
            "free package this deployment's key subscribes to. Standard "
            "PAAS keys override this to https://open.bigmodel.cn/api/paas/v4/ "
            "via env."
        ),
    )
    GLM_EMBEDDING_BASE_URL: str = Field(
        default="https://open.bigmodel.cn/api/paas/v4/",
        description=(
            "Endpoint for GLM embeddings, independent of GLM_BASE_URL: the "
            "Coding Plan chat endpoint does not serve embedding models "
            "(HTTP 400 error 1211), while the standard PAAS endpoint serves "
            "embedding-2/embedding-3 and accepts Coding Plan keys "
            "(live-verified 2026-11-12)."
        ),
    )

    # MiniMax: OpenAI-compatible domestic provider serving two roles —
    # resilience backup right after GLM, and the speed (light) tier for
    # latency-sensitive quality-tolerant call sites. CN endpoint by
    # default; global deployments override to https://api.minimax.io/v1.
    MINIMAX_API_KEY: str | None = Field(default=None, description="MiniMax API key")
    MINIMAX_MODEL: str = Field(default="MiniMax-M3", description="MiniMax model name")
    MINIMAX_LIGHT_MODEL: str = Field(
        default="MiniMax-M2.7-highspeed",
        description=(
            "MiniMax model for the light (classification) tier — "
            "highspeed variants trade answer polish for latency."
        ),
    )
    MINIMAX_BASE_URL: str = Field(
        default="https://api.minimaxi.com/v1",
        description="MiniMax OpenAI-compatible endpoint (CN default)",
    )

    # Kimi Coding Plan: OpenAI-compatible membership endpoint. It is an
    # intent-only speed provider by default; its highspeed model requires
    # temperature=1, enforced by KimiCodingClient.
    KIMI_API_KEY: str | None = Field(default=None, description="Kimi Coding Plan API key")
    KIMI_MODEL: str = Field(
        default="kimi-for-coding",
        description="Kimi Coding model used for explicit provider construction",
    )
    KIMI_INTENT_MODEL: str = Field(
        default="kimi-for-coding-highspeed",
        description="Kimi Coding highspeed model for intent detection",
    )
    KIMI_BASE_URL: str = Field(
        default="https://api.kimi.com/coding/v1",
        description="Kimi Coding OpenAI-compatible endpoint (CN default)",
    )

    # LLM Resilience (retry + circuit breaker + provider failover)
    LLM_RESILIENCE_ENABLED: bool = Field(
        default=True,
        description="Wrap the LLM chain with retry/backoff, circuit breaker, failover",
    )
    LLM_MAX_RETRIES: int = Field(
        default=2, ge=0, description="Retries per provider for transient LLM failures"
    )
    LLM_RETRY_BACKOFF_BASE: float = Field(
        default=0.5, description="Base delay (seconds) for exponential backoff"
    )
    LLM_CIRCUIT_FAILURE_THRESHOLD: int = Field(
        default=5, ge=1, description="Consecutive failures before a provider circuit opens"
    )
    LLM_CIRCUIT_RECOVERY_SECONDS: float = Field(
        default=30.0, description="Seconds an open circuit waits before probing again"
    )

    # Agent mode (LLM function-calling loop)
    AGENT_TOOLS_ENABLED: bool = Field(
        default=True,
        description=(
            "Route task intents through the LLM function-calling agent loop "
            "(the deep-funnel serving layer). On by default: every failure "
            "path degrades into the deterministic slot pipeline (provider "
            "without function calling, loop error, budget exhaustion), "
            "irreversible tools stay confirmation-gated, and the request "
            "LLM budget caps the pathological tail"
        ),
    )
    AGENT_MAX_STEPS: int = Field(
        default=3,
        ge=1,
        description="Maximum model rounds per agent run (loop bound)",
    )
    COMMERCE_COMPACT_LOOKUP: bool = Field(
        default=True, description="Use a smaller first planning step for simple storefront reads."
    )
    COMMERCE_AGENT_MAX_STEPS: int = Field(
        default=20,
        ge=1,
        description=(
            "Model rounds per shopping-agent run. A full minting journey "
            "is the long tail: search → discover → (1-2 re-searches) → "
            "propose → re-search → summary reaches 7-8 rounds; 6 silently "
            "truncated first-time mints into the fallback apology. 20 "
            "absorbs chatty re-searches with the LLM call budget "
            "(CHAT_LLM_CALL_BUDGET) as the harder ceiling above it."
        ),
    )
    AGENT_KNOWLEDGE_TOOL_ENABLED: bool = Field(
        default=True,
        description=(
            "Register the read-only KB search tool for the agent loop "
            "(mid-task policy grounding; fail-open)"
        ),
    )
    AGENT_ESCALATE_TOOL_ENABLED: bool = Field(
        default=True,
        description=(
            "Register the human-handoff tool for the agent loop (routes "
            "unresolvable cases into the SLA queue mid-run; fail-open)"
        ),
    )

    # MCP tool facade (Phase C): read-only remote tools imported from an
    # MCP-shaped manifest (name/description/inputSchema, stateless
    # JSON-RPC tools/call). Write tools are rejected at load time.
    MCP_TOOLS_ENABLED: bool = Field(
        default=False,
        description="Import read-only remote tools from the MCP manifest into the tool registry",
    )
    MCP_TOOLS_MANIFEST: str = Field(
        default="",
        description="Path to the MCP tool manifest JSON; empty = no remote tools",
    )
    MCP_TOOL_TIMEOUT_SECONDS: float = Field(
        default=5.0,
        gt=0,
        description="Per-call timeout for remote MCP tool invocations",
    )

    # FAQ fast path (curated semantic match over pre-approved answers)
    FAQ_ENABLED: bool = Field(
        default=True,
        description="Serve curated FAQ answers by semantic match before RAG",
    )
    FAQ_SIMILARITY_THRESHOLD: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Cosine similarity required to serve a curated FAQ answer",
    )
    FAQ_DATA_FILE: str = Field(
        default="",
        description="FAQ JSON file path; empty = bundled app/services/faq/faqs.json",
    )

    GUEST_INTENT_FUNNEL_ENABLED: bool = Field(
        default=True, description="Try shared support and catalog routing before the guest LLM."
    )
    GUEST_INTENT_VECTOR_ENABLED: bool = Field(
        default=True, description="Use exemplar recall for guest routing only."
    )
    # Auto reuses the configured GLM embedding provider. Other providers keep offline BGE.
    GUEST_INTENT_EMBEDDING_PROVIDER: Literal["auto", "local", "glm"] = "auto"
    GUEST_INTENT_GLM_THRESHOLD: float = Field(default=0.68, ge=0, le=1)
    GUEST_INTENT_GLM_MARGIN: float = Field(default=0.05, ge=0, le=1)

    # Intent exemplar recall (funnel layer 2: vector recall between rules
    # and the LLM leg). Default off: enable after the intent golden set passes.
    INTENT_EXEMPLAR_ENABLED: bool = Field(
        default=False,
        description="Recall intent labels from the shipped exemplar library before the LLM leg",
    )
    INTENT_EXEMPLAR_SIMILARITY_THRESHOLD: float = Field(
        default=0.82,
        ge=0.0,
        le=1.0,
        description="Cosine similarity required for an exemplar-recall intent verdict",
    )
    INTENT_EXEMPLAR_MARGIN: float = Field(
        default=0.06,
        ge=0.0,
        le=1.0,
        description="Required gap between top-1 and top-2 exemplar scores (confusable guard)",
    )
    INTENT_EXEMPLAR_DATA_FILE: str = Field(
        default="",
        description="Intent exemplar JSON path; empty = bundled app/services/intent/intent_exemplars.json",
    )
    INTENT_EXEMPLAR_RETRY_BACKOFF_SECONDS: float = Field(
        default=30.0,
        gt=0.0,
        description="Initial backoff window after a failed exemplar-table bulk embed",
    )
    INTENT_SAMPLE_LOG_FILE: str = Field(
        default="",
        description=(
            "Optional JSONL sink of terminal intent verdicts (query, layer, label) "
            "for later small-model distillation; empty = off"
        ),
    )

    # Two-stage tool selection (recall candidates before schema injection
    # into the agent loop). Default off: enable after the tool-selection
    # golden set passes at target registry sizes.
    TOOL_SELECTION_ENABLED: bool = Field(
        default=False,
        description="Recall top-k candidate tool schemas before agent injection",
    )
    TOOL_SELECTION_TOP_K: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Candidate tool schemas injected per agent turn after recall",
    )
    TOOL_SELECTION_FULL_INJECTION_THRESHOLD: int = Field(
        default=30,
        ge=1,
        description=(
            "Registries at or below this size always get full-schema "
            "injection; recall only engages past it"
        ),
    )
    TOOL_SELECTION_RETRY_BACKOFF_SECONDS: float = Field(
        default=30.0,
        gt=0.0,
        description="Initial backoff window after a failed tool-index bulk embed",
    )

    # Claim gate (Phase A2): verify generated policy claims (SLA days,
    # return windows, money caps/amounts, action assertions) against the
    # curated fact table
    FACT_CLAIM_CHECK_ENABLED: bool = Field(
        default=True,
        description="Verify generated policy claims against the curated fact table before responses leave the graph",
    )

    # Document ingestion: sources/jobs are durable in PostgreSQL.
    DOCUMENT_MAX_BYTES: int = Field(default=50 * 1024 * 1024, gt=0)
    DOCUMENT_CHUNK_SIZE: int = Field(default=512, ge=64, le=2048)
    DOCUMENT_CHUNK_OVERLAP: int = Field(default=50, ge=0)
    DOCUMENT_WORKER_ENABLED: bool = Field(default=True)
    DOCUMENT_WORKER_POLL_SECONDS: float = Field(default=2.0, gt=0)
    DOCUMENT_OCR_LANGUAGES: str = Field(default="eng+chi_sim")

    # Embedding Models
    EMBEDDING_PROVIDER: str = Field(
        default="local", description="Embedding provider (local, glm, openai)"
    )
    EMBEDDING_MODEL: str = Field(default="bge-m3", description="Embedding model name")
    EMBEDDING_CACHE_TTL: int = Field(
        default=604800, description="Embedding cache TTL in seconds (7 days)"
    )
    EMBEDDING_DEVICE: str = Field(
        default="cpu", description="Device for local embeddings (cpu, cuda)"
    )

    # Security
    GUEST_COOKIE_SECURE: bool = Field(
        default=True,
        description="Send the anonymous visitor cookie only over HTTPS (local tests may override)",
    )
    GUEST_SESSION_TTL_SECONDS: int = Field(
        default=604800,
        gt=0,
        le=2592000,
        description="Server-side maximum lifetime of an anonymous visitor credential",
    )
    DEMO_MODE: bool = Field(
        default=True,
        description=(
            "Public-demo posture: anonymous visitors may chat and read/clear "
            "unmarked shared sessions. Private sessions always require their "
            "authenticated owner; knowledge management and QA always require "
            "an active administrator. Set false for token-only identity and "
            "ownership checks on every chat session."
        ),
    )
    SECRET_KEY: str = Field(
        default_factory=lambda: secrets.token_urlsafe(32), description="Secret key for JWT signing"
    )
    JWT_ALGORITHM: str = Field(default="HS256", description="JWT algorithm")
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=30, description="JWT access token expiration"
    )
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = Field(
        default=7, description="JWT refresh token expiration"
    )

    # Memory Management
    MEMORY_TYPE: str = Field(
        default="optimized",
        description="Memory strategy (sliding_window, summarization, hybrid, optimized)",
    )
    MEMORY_MAX_RECENT: int = Field(default=3, description="Max recent messages to always include")
    MEMORY_MAX_RELEVANT: int = Field(default=5, description="Max relevant historical messages")
    MEMORY_RELEVANCE_THRESHOLD: float = Field(
        default=0.5, description="Minimum similarity for relevance filtering"
    )
    MEMORY_TOKEN_BUDGET: int = Field(default=4096, description="Max tokens for chat history")
    # The session-history window the dialogue graph reads per turn (LLM
    # context). This was a hardcoded 6 in the history provider, invisible
    # to configuration: an entity a customer states (an order number) leaves
    # the model's view after ~3 turns. Measured: with 6, a number given in
    # turn 1 is gone from the prompt by turn 4 regardless of session length.
    # Raise it to keep context longer at a linear token cost per turn.
    HISTORY_WINDOW_TURNS: int = Field(
        default=6,
        ge=1,
        le=100,
        description="Recent messages the graph reads as per-turn dialogue history",
    )
    # Cross-day resume (C2): when a turn arrives after this many hours and
    # a task is unfinished, the reply carries a recap ("上次在办理退款，
    # 还差：退款原因"). 0 disables.
    CROSS_DAY_GAP_HOURS: float = Field(
        default=24.0,
        ge=0.0,
        description="Idle gap that triggers a cross-day task recap on the next turn; 0 disables",
    )

    # Knowledge-gap telemetry
    KNOWLEDGE_GAP_SAMPLE_RATE: float = Field(
        default=1.0,
        description="Fraction of knowledge gaps to record (volume valve for hot paths)",
    )

    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = Field(default=60, description="Rate limit per minute")
    RATE_LIMIT_PER_HOUR: int = Field(default=1000, description="Rate limit per hour")

    # Neo4j Graph Database
    NEO4J_URI: str = Field(default="bolt://localhost:7687", description="Neo4j bolt URI")
    NEO4J_USER: str = Field(default="neo4j", description="Neo4j username")
    NEO4J_PASSWORD: str = Field(default="password", description="Neo4j password")
    NEO4J_DATABASE: str = Field(default="neo4j", description="Neo4j database name")
    NEO4J_MAX_CONNECTION_POOL_SIZE: int = Field(
        default=50, description="Neo4j connection pool size"
    )
    NEO4J_CONNECTION_TIMEOUT: float = Field(
        default=30.0, description="Neo4j connection timeout seconds"
    )

    # GraphRAG Feature Flags
    GRAPH_RAG_ENABLED: bool = Field(default=False, description="Enable GraphRAG features")
    GRAPH_RAG_EXTRACTION_ENABLED: bool = Field(
        default=True, description="Enable entity extraction during ingestion"
    )
    GRAPH_RAG_COMMUNITY_ENABLED: bool = Field(
        default=False, description="Enable community detection and summarization"
    )
    GRAPH_RAG_COMMUNITY_MIN_SIZE: int = Field(
        default=3, description="Minimum community size for Leiden"
    )
    GRAPH_RAG_COMMUNITY_MAX_LEVELS: int = Field(
        default=5, description="Max hierarchy levels for community detection"
    )
    GRAPH_RAG_FUSION_WEIGHT: float = Field(
        default=0.5, description="Weight for graph results in fusion (0.0-1.0)"
    )
    GRAPH_RAG_TEXT_TO_CYPHER_ENABLED: bool = Field(
        default=True, description="Enable Text-to-Cypher query mode"
    )
    GRAPH_RAG_MAX_HOPS: int = Field(
        default=3, description="Maximum traversal depth for graph queries"
    )

    # Slot Filling
    SLOT_FILLING_ENABLED: bool = Field(
        default=True, description="Enable slot filling after intent detection"
    )
    SLOT_FILLING_TYPE: str = Field(
        default="hybrid", description="Slot filler type: rule_based, hybrid"
    )
    SLOT_LLM_EXTRACTION_ENABLED: bool = Field(
        default=True,
        description="LLM pass for task slot extraction when regex finds nothing new",
    )

    # Guardrails
    GUARDRAILS_ENABLED: bool = Field(default=True, description="Enable input/output guardrails")
    GUARDRAILS_INPUT_ENABLED: bool = Field(
        default=True, description="Enable input guardrail (injection detection, PII redaction)"
    )
    GUARDRAILS_OUTPUT_ENABLED: bool = Field(
        default=True, description="Enable output guardrail (PII redaction in responses)"
    )
    GUARDRAILS_PII_REDACTION_ENABLED: bool = Field(
        default=True, description="Enable PII redaction in input and output"
    )

    # Reranker
    RERANKER_ENABLED: bool = Field(
        default=False,
        description=(
            "Enable reranking in retrieval pipeline. Off by default: no node "
            "on the per-turn path consumes the reranker yet, and the "
            "CrossEncoder costs ~GB of RSS per process/replica"
        ),
    )
    RERANKER_TYPE: str = Field(
        default="cross_encoder",
        description="Reranker type: cross_encoder, llm, chained, noop",
    )
    RETRIEVAL_CANDIDATE_POOL: int = Field(
        default=10,
        description="Hybrid search candidate pool size before reranking",
    )
    RETRIEVAL_TOP_K: int = Field(
        default=3,
        description="Documents delivered to generation after reranking",
    )
    RERANKER_MODEL: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for reranking",
    )
    RERANKER_DEVICE: str = Field(
        default="cpu", description="Device for cross-encoder model (cpu, cuda)"
    )
    RERANKER_TOP_N: int = Field(
        default=5, description="Number of results after first-stage reranking"
    )
    RERANKER_LLM_SECOND_STAGE: bool = Field(
        default=False,
        description="Enable LLM as second-stage reranker after CrossEncoder",
    )
    RERANKER_LLM_TOP_N: int = Field(
        default=3, description="Number of results after LLM second-stage reranking"
    )

    MERCHANT_DEMO_ENABLED: bool = True
    MERCHANT_ENABLED: bool = False
    MERCHANT_WRITE_ENABLED: bool = False
    MERCHANT_TOKEN: str = Field(default="", repr=False)

    # Commerce provider (facts service for the shopping workflow)
    COMMERCE_PROVIDER_MODE: Literal["mock", "external"] = Field(
        default="mock",
        description=(
            "Source of commerce facts: mock (local SQLite emulator) or external "
            "(internal HTTP provider). Explicit choice; never falls back at runtime."
        ),
    )
    COMMERCE_PROVIDER_URL: str = Field(
        default="",
        description=(
            "Base URL of the internal commerce provider HTTP service "
            "(required for external mode, e.g. http://commerce-provider:8000)"
        ),
    )
    COMMERCE_PROVIDER_TOKEN: str = Field(
        default="",
        description="Bearer token for the internal commerce provider (empty on a protected network)",
    )
    COMMERCE_PROVIDER_TIMEOUT_SECONDS: float = Field(
        default=5.0,
        gt=0,
        description="Bounded timeout for every commerce provider HTTP call",
    )
    COMMERCE_EXTERNAL_PROVIDER_URL: str = Field(
        default="",
        description=(
            "Optional second commerce provider for externally mapped categories. "
            "Empty keeps the existing single-provider behavior."
        ),
    )
    COMMERCE_EXTERNAL_PROVIDER_TOKEN: str = Field(
        default="",
        description="Bearer token for the optional external commerce provider",
    )
    COMMERCE_EXTERNAL_PROVIDER_TIMEOUT_SECONDS: float = Field(
        default=5.0,
        gt=0,
        description="Bounded timeout for optional external commerce provider calls",
    )

    # Commerce spend limits (scoped delegation guard on order creation).
    # 0 disables a limit; over-limit commits create a spend_limit handoff
    # ticket instead of an order.
    COMMERCE_SPEND_LIMIT_SINGLE_CENTS: int = Field(
        default=0,
        ge=0,
        description="Per-order spend cap in minor units (cents/fen); 0 disables",
    )
    COMMERCE_SPEND_LIMIT_DAILY_CENTS: int = Field(
        default=0,
        ge=0,
        description="Rolling 24h per-visitor paid-order spend cap in minor units; 0 disables",
    )
    COMMERCE_MOCK_RESERVATION_TTL_SECONDS: int = Field(
        default=900, ge=1, le=86_400, description="Unpaid mock-order stock reservation window"
    )
    COMMERCE_MOCK_DATABASE_PATH: str = Field(
        default="commerce_mock.sqlite3",
        description=(
            "Dedicated SQLite file for mock-provider commerce facts when the "
            "wired session maker is not SQLite (production main DB isolation); "
            "SQLite-bound makers (tests) ignore this path"
        ),
    )

    # Commerce proactive price watch (pre-authorized condition + trigger + ask).
    # A watch rule is the visitor's explicit pre-authorization for the agent
    # to ASK when the price condition holds; rules are notify-only and never
    # create orders or payments. Trigger evaluation is event-driven
    # (conversation-time price reads); production would add a cron/worker.
    COMMERCE_WATCH_MAX_RULES_PER_VISITOR: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Cap on simultaneously armed price-watch rules per visitor",
    )
    COMMERCE_WATCH_MAX_AGE_DAYS: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Upper bound on a watch rule's lifetime before it expires silently",
    )

    # Monitoring
    ENABLE_METRICS: bool = Field(default=True, description="Enable Prometheus metrics")
    METRICS_PORT: int = Field(default=9090, description="Metrics port")
    ENABLE_TRACING: bool = Field(default=False, description="Enable OpenTelemetry tracing")
    OTEL_ENDPOINT: str = Field(default="http://jaeger:4317", description="OpenTelemetry endpoint")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @field_validator("ANTHROPIC_API_KEY")
    @classmethod
    def ignore_legacy_template_key(cls, value: str | None) -> str | None:
        """Old copies of the sample environment must not activate a provider."""
        key = (value or "").strip()
        if not key or re.fullmatch(
            r"(?:sk-ant-)?your[-_]anthropic[-_]api[-_]key(?:[-_]here)?", key, re.I
        ):
            return None
        return key

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: str | list[str]) -> list[str]:
        """Parse CORS origins from string or list"""
        if isinstance(v, str):
            import json

            try:
                origins: list[str] = json.loads(v)
                return origins
            except json.JSONDecodeError:
                return [origin.strip() for origin in v.split(",")]
        return v

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        """Validate database URL format"""
        if not v.startswith(("postgresql+asyncpg://", "postgresql://")):
            raise ValueError("Database URL must use postgresql+asyncpg:// scheme")
        return v

    @field_validator("COMMERCE_PROVIDER_URL")
    @classmethod
    def validate_commerce_provider_url(cls, v: str, info: ValidationInfo) -> str:
        """External facts require an explicit provider URL; fail fast at startup."""
        url = v.strip()
        if info.data.get("COMMERCE_PROVIDER_MODE") == "external" and not url:
            raise ValueError(
                "COMMERCE_PROVIDER_URL is required when COMMERCE_PROVIDER_MODE=external"
            )
        if url and not url.startswith(("http://", "https://")):
            raise ValueError("COMMERCE_PROVIDER_URL must use http:// or https://")
        return url

    @field_validator("DOCUMENT_CHUNK_OVERLAP")
    @classmethod
    def validate_document_overlap(cls, value: int, info: ValidationInfo) -> int:
        if value >= info.data.get("DOCUMENT_CHUNK_SIZE", 512):
            raise ValueError("DOCUMENT_CHUNK_OVERLAP must be smaller than DOCUMENT_CHUNK_SIZE")
        return value

    @field_validator("SECRET_KEY")
    @classmethod
    def validate_secret_key(cls, v: str, info: ValidationInfo) -> str:
        """Validate secret key is not default in production"""
        if len(v) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters")
        # A per-process random default breaks JWT validation across replicas
        # (token minted by replica A is rejected by replica B). Production
        # deployments must inject one shared key via the environment.
        if info.data.get("ENVIRONMENT") == "production" and "SECRET_KEY" not in os.environ:
            raise ValueError(
                "SECRET_KEY must be set via environment in production: "
                "the per-process random default breaks JWT auth across replicas"
            )
        return v


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.

    This function caches the settings to avoid reloading from environment variables
    on every access. The cache is created once per process.

    Returns:
        Settings: Application settings instance
    """
    return Settings()


# Global settings instance
settings = get_settings()
