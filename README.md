<div align="center">

# Agent Store

**A shopping and customer-support agent demo: explore products, compare choices, review simulated transactions and ask for help in one conversation. Built with FastAPI and LangGraph.**

[![Live Demo](https://img.shields.io/badge/LIVE-DEMO-brightgreen?style=for-the-badge&logo=vercel)](https://benluo.art/store/)
[![Release](https://img.shields.io/github/v/release/Bensonluo/agent_stores?style=for-the-badge)](https://github.com/Bensonluo/agent_stores/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/Bensonluo/agent_stores/ci.yml?branch=main&style=for-the-badge)](https://github.com/Bensonluo/agent_stores/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/Bensonluo/agent_stores?style=for-the-badge)](https://github.com/Bensonluo/agent_stores/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-FF6B6B)](https://github.com/langchain-ai/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

`commerce: open need → virtual-catalog search → staged quote-confirm → CAS + idempotent order/pay → order timeline`

`support: intent routing → slot filling / tool call / FAQ fast path / agent loop / hybrid retrieval → claim-gated streaming → handoff`

The bundled frontend is bilingual and follows the visitor's language. [Try the live demo](https://benluo.art/store/).

</div>

---

## 📌 Table of Contents

- [Why This Project](#-why-this-project)
- [Key Highlights](#-key-highlights)
- [How It Works](#-how-it-works)
- [Quick Start](#-quick-start)
- [Live Demo](#-live-demo)
- [Architecture](#-architecture)
- [Configuration](#-configuration)
- [Testing & Quality](#-testing--quality)
- [Roadmap](#-roadmap)
- [中文说明](#-中文说明)

---

## 💡 Why This Project

Agent Store demonstrates a shopping and support journey in one conversation. Visitors can explain a need, compare product attributes, preview combinations, review a quote, and ask about an order or return policy. The catalog, inventory, orders, payments and refunds are simulated: no real money is charged. Ordering and simulated payment require separate confirmations; version checks, idempotency keys and server-authoritative cards support recovery when a result is uncertain.

The same engine solves the customer-service version of that trust problem: resolve business requests while keeping policy answers, task state, and staff handoffs consistent. Users interrupt a refund flow to ask a question; policies change after an answer was sent; human agents need the original context rather than a fresh conversation.

The system connects a 16-node LangGraph dialogue engine with a deterministic virtual-catalog commerce provider (SKU facts projected on demand from a stable 8-digit address space), hybrid retrieval, versioned document ingestion, claim-gated streaming, and assigned-agent handoff. Business actions use a ToolRegistry; completed actions remain terminal so task resumption cannot silently execute them twice.

### Enterprise architecture and delivery

- **Knowledge lifecycle:** retain original documents, process immutable revisions asynchronously, recover interrupted ingestion, and preserve the answer-time citation snapshot.
- **Access and continuity:** private sessions enforce authenticated ownership in both Demo and strict modes; assigned staff can read context and send separate human replies. PostgreSQL checkpoints persist dialogue state.
- **Operations:** epoch-scoped caches, Redis rate limiting, metrics and alert rules, tracing hooks, replica deployment templates, and a PostgreSQL backup/recovery runbook.
- **Integration:** five bundled mock business-tool handlers define the refund/return/order/logistics/complaint interface; connect enterprise business APIs through the registry. Multi-tenant knowledge isolation remains on the roadmap.

Deployment commands below start a single API instance. Replica templates, optional GraphRAG and monitoring are configured separately. Recorded verification results and their scope are listed under [Testing & Quality](#-testing--quality).

### Similar projects

The RAG space has strong general-purpose engines and platforms. In the agentic-commerce
niche, platform MCP servers (Shopify, Stripe, Spree, Medusa) expose store management,
and protocol work (ACP, Google's UCP) standardizes discovery and payment. A few
reference points:

| Project | Lane | Stack |
|---|---|---|
| [RAGFlow](https://github.com/infiniflow/ragflow) | Agent-native RAG engine / context infrastructure | Go / Python |
| [Onyx](https://github.com/onyx-dot-app/onyx) | Enterprise AI chat platform, broad LLM and connector support | Python |
| [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) | Local-first document chat and agent workspace | JavaScript |
| [LightRAG](https://github.com/HKUDS/LightRAG) | Simple and fast graph-based RAG (EMNLP 2025) | Python |
| [Kotaemon](https://github.com/Cinnamon/kotaemon) | Document-chat tool with a clean UI | Python |
| [Agentic Commerce Protocol](https://github.com/agentic-commerce-protocol/agentic-commerce-protocol) | Open standard for agent ↔ merchant commerce interactions | Spec |
| [Universal Commerce Protocol](https://github.com/universal-commerce-protocol/ucp) | Google-backed open standard for agent-initiated payments with cryptographic proof of user consent | Spec |

This repo combines a simulated shopping journey with customer support: confirmation-gated quote → order → simulated payment, controlled streaming, human handoff, and a runnable demo. The ACP and UCP rows are complementary standards rather than competitors; this demo includes an MCP surface and does not claim a real payment or merchant integration.

---

## ✨ Key Highlights

| Capability | Implementation | Business purpose |
|---|---|---|
| Simulated shopping agent | Open need → category mapping → tool loop (20 steps / 30 LLM calls), staged quote→order→simulated payment with CAS + idempotency | Review a quote and separately confirm an order and its simulated payment |
| Shopping continuity and comparison | Session-scoped needs, provider-backed comparison fields and requirement checks | Compare candidates; surface missing or unverified attributes for review |
| Bundle previews | Server-calculated subtotals, budget and stock checks, with the existing cart retained | Compare combinations before adding the chosen items |
| Order timeline | Full event chain rebuilt from authoritative purchase/operation/confirmation rows, read-only and owner-scoped | Answer "what happened to my order" from facts, not narration |
| Stateful task execution | 16-node StateGraph, five-way routing, slot collection, task stack, ToolRegistry | Complete requests across interruptions without repeating completed actions |
| Versioned support knowledge | Retained sources, immutable revisions, retryable ingestion, stable passage IDs | Trace an answer back to the policy version used at the time |
| Retrieval and answer control | Vector + BM25 + RRF + reranking, optional GraphRAG, sentence-level claim gates | Retrieve relevant evidence and check curated policy facts before streaming |
| Retrieval resilience | Empty KB answered as honest "no evidence" (not a false outage); embedding-provider switches get dimension-drift detection — empty collections rebuild at the new size, populated ones fail with both dimensions and the fix; a collection deleted at runtime recovers via one latch-reconcile retry per call | Keep first-run trust and survive provider switches and ops mistakes without a process restart |
| Human handoff | Private sign-in workspace, tickets/queue, assigned context, two-way human messages, atomic final reply/closure | Carry context into staff handling and deliver a saved explanation |
| Operational control | Epoch-scoped L0/L1/L2 cache, metrics/alerts, tracing, rate limits | Inspect latency, outcomes, cache consistency and load |

**Recorded quality baseline (2026-11-14):** 4148 passing tests, 3 opt-in scenarios skipped by default, 4 expected failures, 93.71% coverage. Containment rate measures sessions without handoff or downvote; confirmed resolution, reopen counts and human QA are tracked separately. Failed, completed and latest-failed reply cohorts are also reported independently.

[Answer citation contract](docs/design/answer-citations.md) · [Staff handoff context](docs/operations/handoff-context.md) · [Backup and recovery](docs/operations/backup-and-recovery.md) · [All docs](docs/README.md)

---

## 🔄 How It Works

One conversation thread covers the whole journey — consult, buy, get support, and come back:

```mermaid
flowchart TB
    visitor["Anonymous visitor<br/>(cookie identity, no signup)"]

    subgraph consult["1 · Consult — grounded answers"]
        ask["Ask products, prices, policies"]
        grounded["Hybrid retrieval + citations<br/>claim-gated policy numbers"]
        ask --> grounded
    end

    subgraph buy["2 · Buy — transactional agent"]
        search["Shopping agent search<br/>deterministic virtual catalog"]
        quote["Cart → itemized quote"]
        confirmOrder{"Confirm order"}
        order["Simulated order"]
        confirmPayment{"Confirm payment"}
        pay["Simulated payment<br/>CAS + idempotency keys"]
        search --> quote --> confirmOrder
        confirmOrder -- "approve" --> order --> confirmPayment
        confirmOrder -- "change mind" --> quote
        confirmPayment -- "approve" --> pay
    end

    subgraph aftersale["3 · After-sale — customer service"]
        track["Order timeline<br/>from authoritative rows"]
        refund["Support request<br/>confirmation when required"]
        resolved{"Resolved?"}
        staff["Human handoff<br/>staff workbench with full context"]
        done["Resolution recorded + QA sample"]
        track --> refund --> resolved
        resolved -- "no" --> staff
        resolved -- "yes" --> done
    end

    visitor --> ask
    grounded --> search
    pay --> track
    staff -. "conversation continues with memory" .-> ask
    done -. "cross-session facts" .-> ask
```

### Turn-level walkthrough

A user says *"I want a refund"*. Here's what happens:

```
1. guardrail        → scan for prompt injection, redact PII
2. detect_intent    → classify: refund (task) | policy (rag) | chitchat (direct) ...
3. handle_switch    → if intent changed, push current state to stack
4. route_intent     → dispatch to the right branch
   ├── task  → collect_slots → execute_tool → generate_response
   ├── faq   → faq_lookup (curated answer, no retrieval hop)
   ├── rag   → rag_lookup   → generate_response
   ├── agent → handle_agent (LLM tool loop)
   └── direct → direct_response
5. generate_response → claim-gated streaming (policy numbers verified
                        sentence-by-sentence before they leave the stream)
6. handle_handoff   → emotion/complexity trigger → ticket + queue/AHT info
7. checkpoint       → save state by session_id (Postgres checkpointer,
                      resume on next turn)
```

### Multiple requests in one message

One message can carry several requests. Each is handled as its own request, in order:

- Read-only requests such as tracking an order are answered in the same turn.
- Refunds and returns are queued one at a time, and **one confirmation resolves one action**. The next write asks for its own confirmation.
- Each request keeps its own order and slots: `Track order ORD1001, then refund order ORD1002 because damaged` tracks the first and stages a refund for the second.
- A conditional request checks status first instead of executing: `如果 ORD1001 坏了，退货 ORD1001，原因是损坏` offers a status check before any return is staged.
- Cancel, decline or a handoff stops the remaining queue.

Run the keyless, synthetic detection comparison with
`python scripts/run_multi_intent_eval.py --json report.json`.
[Design and verification](docs/design/multi-intent-queueing.md) distinguish
classification scores from graph-level execution tests.

### Interrupt and resume a refund

Illustrative support conversation. A resumed request still needs its own confirmation.

```
User: "我要退款"
→ refund, filled={}, pending=[order_id, reason]
→ "请提供您的订单号"

User: "订单号12345"
→ refund, filled={order_id:"12345"}, pending=[reason]
→ "请问退款原因是什么？"

User: "退货政策是什么"        ← 🔄 intent switched!
→ push refund state to stack
→ policy → RAG 检索
→ "退货政策是7天无理由..."
   + "您之前的退款申请需要继续吗？"

User: "继续，原因是质量问题"
→ pop stack → resume refund + filled={order_id:"12345"}
→ filled={order_id:"12345", reason:"质量问题"}, awaiting confirmation
→ "请核对订单号和原因，确认后才会提交模拟退款。"

User: "确认退款"
→ execute_tool: refund → {status:success, refund_id:"RF123456"}
→ "退款已受理，退款单号RF123456"
```

Two safety rules bound the resume feature:

- **Executed tasks are terminal.** Once a task's tool has actually run (a refund
  confirmed, an order queried), it is never pushed onto the stack and never
  auto-resumed — resurrecting it could only re-run an irreversible action
  (a second refund the user never asked for).
- **Unrecognized input is answered, not hijacked.** An "unknown" classification
  never silently resumes a suspended task: the question gets a direct answer
  plus a visible hint that the suspended task is still there; resume happens
  only on an explicit "继续" or by restating the task.

---

## 🚀 Quick Start

### Requirements

- **Platform & runtime** — macOS or Linux (what CI verifies), Docker with
  Compose v2 (`docker compose`; the stack relies on profiles and healthchecks).
- **Loopback ports** — API `8000–8003` (the first replica keeps `8000` for the
  reverse proxy), PostgreSQL `5432`, Redis `6379`, Qdrant `6333/6334`,
  Neo4j `7474/7687`; the `monitoring` profile adds Prometheus `9090` and
  Grafana `3001`. Everything binds to `127.0.0.1` — nothing is exposed off-host.
- **One LLM provider key** — `GLM_API_KEY` by default; OpenAI, Anthropic,
  MiniMax, and Kimi are wired as well, and the failover chain uses every key
  you set.
- **Embeddings** — the quickstart path embeds through your GLM key
  (`EMBEDDING_PROVIDER=glm`, the `.env.example` default; the API image ships
  without the torch stack). Keyless offline BGE-M3 is available via
  `pip install -e ".[local]"` (a 6 GB+ torch install) on a host or venv.
- **Python ≥ 3.11** — for local development, the test suite, and the MCP example.

Copy `.env.example` before `docker compose up`: without an `.env`, Compose
defaults `EMBEDDING_PROVIDER` to `local`, which the stock image does not include.

### Option 1: Docker Compose (recommended)

```bash
git clone https://github.com/Bensonluo/agent_stores.git
cd agent_stores

# Configure environment
cp .env.example .env
# Edit .env: set GLM_API_KEY (and optionally MINIMAX/KIMI for speed tiers)

# Start the service stack (API + PostgreSQL + Redis + Qdrant + Neo4j)
docker compose up -d

# Or with monitoring stack (Prometheus + Grafana)
docker compose --profile monitoring up -d

# Verify
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

**Want the full product with the bundled UI?** The repo ships the standalone
Agent Store page ([`frontend/`](frontend/README.md)) — one command brings up
the page + API + commerce provider + data stores:

```bash
docker compose -f docker-compose.fullstack.yml up -d
# Agent Store page: http://localhost:3000
```

Prefer `make`? `make install`, `make compose-up`, `make test`, `make lint` wrap the same commands — run `make help` for the full list.

### Option 2: Try the Live Demo first

Don't want to deploy? **[Try it online →](https://benluo.art/store/)** — no signup, runs in your browser.

The hosted demo does not require visitors to configure an API key. For a self-hosted stack, configure a supported model key; the Compose example uses GLM embeddings. Local BGE-M3 is optional and requires the additional local dependencies described above.

### Option 3: Local development

For the isolated Docker development stack, both frontends, and browser-based
feature testing, see [LOCAL_DEV_SOP.md](LOCAL_DEV_SOP.md).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Start PostgreSQL + Redis + Qdrant via docker compose
docker compose up -d postgres redis qdrant

# Run migrations & dev server
alembic upgrade head
uvicorn app.main:create_app --factory --reload --host 0.0.0.0 --port 8000
```

📖 **API docs** (when running): http://localhost:8000/docs

### Optional: expose the store as an MCP server

The commerce provider ships a Model Context Protocol surface (Streamable HTTP) — the same authoritative facts and confirmation gates as the REST facade, speakable from any MCP host:

```bash
pip install -e ".[mcp]"
python -m app.commerce_provider.mcp_server --host 127.0.0.1 --port 8072 \
  --database commerce_provider.sqlite3 --token "$COMMERCE_PROVIDER_AUTH_TOKEN"
# MCP endpoint: http://127.0.0.1:8072/mcp  (Bearer token when set; empty token disables auth)
```

Read tools (`search_products`, `get_product`, `get_categories`, `discover_catalog`) answer directly; write tools (`update_cart` → `prepare_quote` → `create_order` → `sandbox_pay`) carry an elicitation-style confirmation and derive `request_key` structurally for idempotent retry handling. Payment is simulated. Every tool declares spec `annotations` (`readOnlyHint` on reads; `idempotentHint` + explicit `destructiveHint` on writes) so MCP hosts can risk-classify calls without reading docstrings.

A runnable client is in [`examples/mcp_shopping_client.py`](examples/mcp_shopping_client.py) —
it connects over Streamable HTTP with the official `mcp` SDK, lists the annotated
tool surface, and walks the complete purchase journey — cart → quote → order →
sandbox pay — answering every live elicitation confirmation by hand (or `--yes`
for scripted demos). It also calls `create_order` twice on purpose: the second
call replays the same order instead of creating a second one, and declining any
gate aborts with zero mutations.

<details>
<summary><b>See it run</b> — illustrative output with sample IDs (<code>--yes</code>)</summary>

```text
$ python examples/mcp_shopping_client.py --yes
connected: 8 tools
  create_order       destructive_hint=False idempotent_hint=True
  discover_catalog   read_only_hint=True
  get_categories     read_only_hint=True
  get_product        read_only_hint=True
  prepare_quote      destructive_hint=False idempotent_hint=True
  sandbox_pay        destructive_hint=False idempotent_hint=True
  search_products    read_only_hint=True
  update_cart        destructive_hint=True idempotent_hint=True

search '无线耳机': 3 result(s), total_estimate=998
  SKU-00007168  恒锐 Astro A0000 耳机  ¥198.00
  SKU-00007169  恒锐 Astro A0000 耳机  ¥198.00
  SKU-00007170  恒锐 Astro A0000 耳机  ¥198.00

get_product SKU-00007168: 恒锐 Astro A0000 耳机 (¥198.00, stock=43, max_order_quantity=10)

=== purchase journey — each write needs a live confirmation ===

  ⟳ server asks: 确认提交购物车变更？
  ✓ auto-approved (--yes)
cart c_example v1 subtotal ¥396.00

  ⟳ server asks: 确认结算当前购物车并生成报价？
  ✓ auto-approved (--yes)
quote q_example total ¥396.00 (expires <timestamp>)

  ⟳ server asks: 确认依据该报价创建订单？
  ✓ auto-approved (--yes)
order o_example status=awaiting_payment

  ⟳ server asks: 确认依据该报价创建订单？
  ✓ auto-approved (--yes)
retry create_order → o_example (same order — replayed, nothing doubled)

  ⟳ server asks: 确认在沙箱中支付该订单？
  ✓ auto-approved (--yes)
payment pay_example status=paid

journey verified: quote → order → replay-safe → paid (sandbox)
```

Answering `n` at any gate instead prints the server's refusal —
`user_declined: 未执行任何变更` — and nothing is written.

</details>

---

## 🌐 Live Demo

![Agent Store · 模拟选购与售后对话 / Shopping and support in the simulated store](assets/store-overview.png)

The product's own page is deployed and interactive at:

> 🎯 **[benluo.art/store/](https://benluo.art/store/)** — the standalone Agent Store page (this repo's `frontend/`, deployed as its own unit); the [project write-up](https://benluo.art/projects/rag-chatbot/) lives on the author's portfolio.

The [portfolio experience](https://benluo.art/projects/rag-chatbot/) also shows the execution chain for a live turn.

Try these scenarios (the demo replies in your language — EN / 中文 both work):
- 🛒 **Shop with confirmation gates**: Say "Gift: noise-cancelling earbuds under ¥400"（送女友一副降噪耳机，预算 400 以内）— compare candidates, choose items and request a quote; ordering and simulated payment each require confirmation
- 🧾 **Track the order**: Ask "Where is my order?"（我的订单怎么样了）— the timeline is rebuilt from authoritative rows (cart versions, quote TTL, order, payment, idempotency receipts)
- 🔄 **Intent switch**: Ask "I want a refund"（我要退款）, partially answer, then ask "What's the return policy?"（退货政策是什么）
- 📚 **RAG retrieval**: Ask about return policy, shipping, warranty
- 🛠️ **Function Calling**: Complete a refund/return/order query workflow

---

## 🏗️ Architecture

### Tech Stack

| Layer | Choice | Why |
|-------|--------|-----|
| **Dialogue orchestration** | LangGraph StateGraph | Conditional routing + checkpointing |
| **API framework** | FastAPI + async | High concurrency, OpenAPI built-in |
| **Vector DB** | Qdrant | Fast hybrid search, open-source |
| **Graph DB** (optional) | Neo4j | Knowledge graph for GraphRAG |
| **Relational DB** | PostgreSQL | Sessions, users, feedback |
| **Cache** | Redis | Rate limiting + L0/L1/L2 answer/semantic/retrieval caches (epoch-scoped) |
| **LLM** | GLM / OpenAI / Anthropic | Auto-fallback by API key availability |
| **Embeddings** | GLM (Compose example); optional local BGE-M3 | Hosted or local embeddings according to configuration |
| **Observability** | OpenTelemetry + Prometheus + Grafana | Inspect demo traces and metrics |

### System Components

Wiring as deployed by `docker-compose.yml` (monitoring stack behind the `monitoring` profile; GraphRAG and the MCP server are opt-in):

```mermaid
flowchart LR
    Visitor["Browser<br/>(guest cookie identity)"]
    Nginx["nginx reverse proxy<br/>(optional, multi-replica upstream)"]

    subgraph app["API container"]
        API["FastAPI<br/>SSE streaming · guardrails · rate limits"]
        Engine["LangGraph dialogue engine<br/>(16 nodes, Postgres checkpointer)"]
        MCP["Commerce MCP server<br/>(optional, mcp extra)"]
    end

    subgraph stores["State & knowledge"]
        PG[("PostgreSQL<br/>sessions · tickets · feedback")]
        Redis[("Redis<br/>rate limits · caches")]
        Qdrant[("Qdrant<br/>vectors + BM25 hybrid")]
        Neo[("Neo4j<br/>(optional GraphRAG)")]
    end

    Provider["commerce-provider<br/>virtual catalog · SQLite WAL<br/>quote → order → simulated pay (CAS + idempotency)"]

    subgraph obs["Observability (optional)"]
        Prom["Prometheus<br/>dns_sd scrape"]
        Graf["Grafana"]
    end

    Visitor --> Nginx --> API
    API --- Engine
    API --> PG
    API --> Redis
    API --> Qdrant
    API -.-> Neo
    API --> Provider
    MCP -.-> Provider
    API -.metrics.-> Prom --> Graf
```

The Compose quick start selects GLM embeddings via `.env.example`; local BGE-M3 is an optional configuration with additional dependencies.

### LangGraph Dialogue Graph

```mermaid
flowchart TD
    START(("turn")) --> begin_turn["begin_turn<br/>reset turn state"]
    begin_turn --> guardrail["guardrail<br/>injection scan · PII redaction"]
    guardrail -- "blocked" --> DONE((end))
    guardrail -- "continue" --> CACHE{{"L0 answer cache"}}
    CACHE -- "hit" --> DONE
    CACHE -- "skip · slots pending" --> collect_slots
    CACHE -- "full" --> detect_intent
    detect_intent --> handle_switch["handle_switch<br/>push / pop task stack"]
    handle_switch --> ROUTE{{"route by intent"}}
    ROUTE -- "task" --> collect_slots["collect_slots"]
    ROUTE -- "knowledge" --> faq_lookup["faq_lookup<br/>curated fast path"]
    ROUTE -- "agent" --> handle_agent["handle_agent<br/>bounded tool loop"]
    ROUTE -- "handoff" --> handle_handoff["handle_handoff<br/>ticket + queue"]
    ROUTE -- "direct" --> direct_response["direct_response"]
    ROUTE -- "meta" --> generate_response
    faq_lookup -- "hit" --> DONE
    faq_lookup -- "miss" --> rag_lookup["rag_lookup<br/>hybrid + optional GraphRAG"]
    handle_agent -- "done" --> DONE
    handle_agent -- "fallback" --> collect_slots
    collect_slots -- "missing" --> generate_response["generate_response<br/>claim-gated stream"]
    collect_slots -- "complete" --> execute_tool["execute_tool"]
    execute_tool -- "staged → confirm" --> DONE
    execute_tool -- "done" --> generate_response
    rag_lookup --> generate_response
    generate_response --> DONE
    direct_response --> DONE
    handle_handoff --> DONE
```

Three wiring details worth knowing (all enforced by tests):

- A knowledge intent tries the curated FAQ fast path **first**; only a miss falls through to full RAG retrieval.
- Confirmation-gated tools **stage** the action and end the turn with a fixed confirmation question before execution.
- A failed agent run (provider without function calling, LLM outage) falls back to the deterministic slot pipeline mid-flow, so the user is still served.

### Project Structure

```
agent_stores/
├── app/
│   ├── api/v1/              # REST endpoints (chat, auth, feedback, docs)
│   ├── services/
│   │   ├── dialogue/        # 🎯 LangGraph engine
│   │   │   ├── graph.py     #   StateGraph construction + compile
│   │   │   ├── nodes.py     #   dialogue node functions + conditional edges (16-node graph)
│   │   │   ├── state.py     #   DialogueState TypedDict
│   │   │   └── tools.py     #   ToolRegistry + 5 mock handlers
│   │   ├── agent/           # Agent tool loop (bounded iterations)
│   │   ├── faq/             # Curated FAQ fast path
│   │   ├── facts/           # Claim gate (stream) + curated facts + user_facts memory
│   │   ├── handoff/         # Human handoff tickets, queue/AHT, knowledge gaps
│   │   ├── retrieval/       # Hybrid search + rerank + Qdrant
│   │   ├── graph/           # GraphRAG (Neo4j, extraction, community)
│   │   ├── intent/          # Rule + LLM + hybrid intent detection
│   │   ├── slot_filling/    # Per-intent slot schemas
│   │   ├── guardrails/      # Input/output safety
│   │   ├── memory/          # 4 memory strategies
│   │   └── llm/             # Multi-provider LLM clients + <think> stream filter
│   ├── models/              # ORM + Pydantic schemas
│   ├── repositories/        # Async data access layer
│   └── tests/               # Unit + integration + e2e
├── deploy/deploy-server.sh  # One-command service deploy (port-pinned, pre-flight gated)
├── deploy/k8s/              # Kubernetes manifests
├── deploy/prometheus/       # Alert rules (SLA / TTFT / claim gate / handoff queue)
└── docker-compose*.yml
```

---

## ⚙️ Configuration

### Core Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `DATABASE_URL` | PostgreSQL connection string | — | ✅ |
| `REDIS_URL` | Redis connection string | — | ✅ |
| `QDRANT_URL` | Qdrant vector DB URL | — | ✅ |
| `SECRET_KEY` | JWT secret key | — | ✅ |
| `GLM_API_KEY` | Zhipu AI GLM API key | — | (any primary LLM) |
| `MINIMAX_API_KEY` | MiniMax generation backup and light-tier primary | — | ❌ |
| `GLM_LIGHT_MODEL` | GLM fallback for the MiniMax-led light tier | `glm-5.3` | ❌ |
| `KIMI_API_KEY` | Kimi Coding generation fallback provider; optional intent override via `INTENT_LLM_PROVIDER=kimi` | — | ❌ |
| `OPENAI_API_KEY` | OpenAI API key | — | (any primary LLM) |
| `ANTHROPIC_API_KEY` | Anthropic API key | — | (any primary LLM) |
| `EMBEDDING_PROVIDER` | Embedding source | `local` | ❌ |
| `GRAPH_RAG_ENABLED` | Enable GraphRAG (needs Neo4j) | `false` | ❌ |

### Pluggable Strategies

The system is designed for swappable components:

```bash
# Intent detection: hybrid | rule_based | llm_based
INTENT_TYPE=hybrid
CONFIDENCE_THRESHOLD=0.7

# Memory: optimized | sliding_window | summarization | hybrid
MEMORY_TYPE=optimized
MEMORY_MAX_RECENT=3
MEMORY_TOKEN_BUDGET=4096

# Retrieval weights
VECTOR_WEIGHT=0.7
USE_RERANKING=true
GRAPH_RAG_FUSION_WEIGHT=0.3   # only if GraphRAG enabled

# Guardrails
GUARDRAILS_ENABLED=true
GUARDRAILS_HARDENING_ENABLED=true

# Authorization posture (review 2026-09-26, #1): DEMO_MODE=true keeps the
# public demo open for unmarked shared sessions. Private sessions always
# require their authenticated owner. Knowledge management and QA require
# active admins in both modes; false enforces token-only chat identity
# and ownership on every session.
DEMO_MODE=true
```

See [.env.example](.env.example) for the full list.

---

## Document ingestion for support knowledge

Chat answers and history include `citations`: reference snapshots with the
document revision, passage, available page/section location, and an excerpt.
Streaming clients opt in with `include_citations: true` to receive the final
`event: citations` frame before `[DONE]`; existing clients retain the text-only
protocol. Historical references keep their original versions after a document
update. These are references supplied for the answer, not proof of each claim.
See the [citation contract](docs/design/answer-citations.md) for compatibility,
location semantics, cache behavior, and source-deletion boundaries.

Uploads retain the original source in PostgreSQL and return **HTTP 202** with
`document_id`, `version_id`, `revision`, and `status`. Existing clients that
expected a completed upload at HTTP 201 must poll the revision endpoint.
The application worker processes queued revisions outside the upload request;
Postgres document locks serialize replacements across replicas. Interrupted
`processing` jobs resume after restart using the same chunk IDs.

| Operation | Endpoint |
|---|---|
| Upload text/Markdown | `POST /api/v1/documents/upload` |
| Upload PDF/TXT/MD | `POST /api/v1/documents/upload/file` |
| List documents | `GET /api/v1/documents` |
| List revisions | `GET /api/v1/documents/{document_id}/versions` |
| Processing status and warnings | `GET /api/v1/documents/versions/{version_id}` |
| Retry a failed/partial latest revision | `POST /api/v1/documents/versions/{version_id}/retry` |
| Download retained original | `GET /api/v1/documents/versions/{version_id}/source` |
| Read normalized text for source offsets | `GET /api/v1/documents/versions/{version_id}/text` |
| Delete indexes and retained sources | `DELETE /api/v1/documents/{document_id}` |
| Check registry, vector store, and worker | `GET /api/v1/documents/health` |

Knowledge lifecycle management requires an active administrator in both Demo
and strict modes, including catalog/version inspection, retained originals and
normalized text. Open registration grants customer access only; customers may
search published evidence but cannot manage shared knowledge. Sensitive document
responses and handled auth/validation errors use private,no-store headers. See
the [knowledge access contract](docs/design/knowledge-access.md).

Text upload example (with an active administrator bearer token):

```json
{
  "document_id": "refund-policy-us",
  "title": "Refund policy",
  "file_type": "md",
  "content": "# Refunds\n\n## Exceptions\nOpened products require review.",
  "metadata": {"lang": "en", "topic": "refunds", "product": "physical-goods", "region": "US"}
}
```

Use the same `document_id` for a replacement. Repeated identical submissions
return the same revision; changes to content, policy scope, or processing
configuration create another revision. Status transitions are
`queued → processing → indexed`; failures are explicit `failed` or `partial`
(the latter means the vector index succeeded but optional graph indexing failed).
Informational OCR/blank-page warnings do not turn a complete index into a partial job.
A failed embedding step preserves the previous index. Qdrant replacement writes
the new points before removing superseded points; it is not a transaction across
Postgres, Qdrant, and Neo4j. New retrieval evidence and cache hits must match the
committed active-version registry; failed/unactivated candidates are withheld.
Publication can temporarily leave no eligible evidence if old points were removed
before a registry failure; retry converges on the retained revision. Existing
active versions remain eligible during a retry attempt. Unregistered raw corpora
must be re-ingested through the durable jobs. Do not run another uncoordinated
writer against the same document IDs. See the
[publication contract and migration boundary](docs/design/knowledge-publication.md).

Each Qdrant point stores `chunk_id`, parent `document_id`, `content`, and metadata:

| Metadata | Contract |
|---|---|
| `document_id`, `version_id`, `chunk_id` | Stable policy identity, immutable revision, deterministic passage ID |
| `index`, `start_pos`, `end_pos` | Chunk order and exact character interval in the retained normalized text |
| `chunk_size`, `chunking_strategy` | Actual character count and splitter used |
| `title`, `original_filename`, `file_type`, `source` | Original source identity, never temporary paths |
| `page_start`, `page_end` | PDF page range; absent for plain text |
| `section_path` | Markdown heading hierarchy, excluding code blocks |
| `lang`, `topic`, `product`, `region`, `category` | Validated author-supplied support scope, usable as retrieval filters |
| `content_hash` | SHA-256 of the uploaded bytes, shared by all chunks in that source revision |
| `pipeline_version`, `embedding_provider`, `embedding_model` | Processing provenance |

Three IDs identify a passage. `document_id` is the logical policy and survives edits; supply it yourself for predictable replacements. `version_id` is one immutable revision. `chunk_id` is one passage, derived deterministically from the revision, splitter, index, offset and content, so a retry overwrites the same points and a new revision never reuses old passage IDs.

Locations are zero-based character offsets into the retained normalized text, with an exclusive end: `chunk.content == normalized_text[start_pos:end_pos]`. PDF pages are one-based; plain text has none. `section_path` is the heading ancestry at the start of the passage.

Scope and provenance answer different questions:

- **Scope** (`lang`, `topic`, `product`, `region`, `category`) is supplied by the author and copied onto every chunk so it can be used as an exact filter. It is not an access-control boundary: tenant isolation, permissions and effective dates are not supported policy controls.
- **Provenance** (`content_hash`, `pipeline_version`, embedding provider/model) records how the evidence was built. Job state, errors and uploader identity stay in the PostgreSQL registry, not in the chunks, and reserved system fields cannot be overwritten by upload metadata.

Citations keep the parent `document_id`. Uploading a policy does not change the curated FAQ or fact-check tables.

PDF extraction keeps page boundaries and layout. Scanned pages are OCR'd locally (Poppler + Tesseract, English and Simplified Chinese, included in the Docker image). A page whose OCR fails fails the job with an actionable error instead of being skipped; blank pages are reported and encrypted PDFs must be unlocked. Complex tables and OCR output still need review against the original.

Before processing documents:

- Run `alembic upgrade head` (the container entrypoint does this). Rebuild the image to install the OCR binaries; local hosts need `pdftoppm`, `tesseract` and the language packs.
- `DOCUMENT_MAX_BYTES` defaults to 50 MiB and chunk size/overlap to 512/50 characters. Original bytes are stored in Postgres, so include them in backup sizing.
- Changing the embedding provider or model requires a new vector collection and re-ingestion.

Backup and restore follow the [backup and recovery runbook](docs/operations/backup-and-recovery.md) and have been tested in a disposable PostgreSQL 16 drill. Qdrant, Neo4j and separately configured checkpoint databases need their own recovery plans.

---

## 🧪 Testing & Quality

```bash
# Maintained core suite (70% minimum; see the dated CI result below)
pytest

# Targeted runs
pytest app/tests/unit/services/dialogue/ -v    # LangGraph tests
pytest app/tests/unit/services/intent/ -v      # Intent detection
# Legacy audit only (contains superseded contracts; not expected to be all green)
pytest app/tests --no-cov

# Use promtool from the deployed Prometheus 2.47.2 release
promtool check rules deploy/prometheus/alerts.yml
promtool test rules deploy/prometheus/containment-alerts.test.yml
```

Answer evaluation separates given-context point coverage from evidence-grounded
pipeline grading. The last live run (2026-10-22, operational-evidence rubric) passed
23 judge controls and 14 bilingual turns using GLM generation and MiniMax judging.
This remains a synthetic isolated measurement, not overall product acceptance.
See the [evaluation runbook](docs/operations/answer-quality-evaluation.md) and
[recorded results](docs/reviews/answer-quality-results-2026-10-22-round9.json).
A separate zero-LLM strict-mode route test now covers owner chat, handoff, claimed
staff context with citations, and denial after resolution.

The live probe checks response/session identity, queued-ticket IDs and policy citation
anchors. Optional authenticated mode allocates owned sessions and reads their history;
a separate staff client can observe ticket/session/owner pairs without claiming tickets.
Default anonymous PASS without a staff observer leaves ticket persistence unverified;
random IDs provide best-effort session isolation.
See the [probe runbook](docs/operations/live-probe.md) for credential configuration,
side effects, bounded queue scans and evidence limits.

### Code Quality Gates

```bash
# Full checks used by CI
ruff check app/
ruff format --check app/
mypy app/
```

### Public visitor chat and text commerce

The public page needs no signup. Visitors can use chat together with product comparison, preview, add-to-cart and checkout controls.

- **Search and compare.** Describe who the product is for, your budget and must-haves. The store distinguishes catalog matches, possible conflicts and unknowns. Suitability inferred from a use case is advisory. Select two or three products to compare current attributes and prices by SKU.
- **Preview and confirm.** Preview combinations with the current cart and budget, then review the quote. Ordering and simulated payment require separate confirmations; expired quotes need a fresh calculation.
- **Continue across tasks.** Combine a product search with an independent order lookup and a policy question. If policy eligibility is required, a general policy alone cannot establish that an item qualifies. A new cart can be started while an earlier order awaits simulated payment.
- **Check server facts.** Structured product cards and transaction records use the separate `commerce-provider` service. Check model narration against these facts; a purchase requires the service-side workflow.
- **Recover before retrying.** The UI can check an uncertain operation before retrying, and service-side version checks and idempotency keys guard supported actions against duplicate execution.

All commerce is simulated, including full-order refunds for eligible paid orders. Real payments, supplier integration and production capacity are not verified. Policy sources can be shown when available; an answer should state when evidence is insufficient. See the [public commerce contract](docs/design/public-commerce.md).

**Historical CI run on [main](https://github.com/Bensonluo/agent_stores/actions/runs/52012409113)** recorded 9,420 Python tests passed, 3 failed, 10 skipped and 6 expected failures. The run also reported lint and dependency audit failures. The visitor farm contains 250 synthetic scenarios across 16 categories and 635 scripted steps. Reports separate live runs, offline regrading and unexecuted cases. These counts describe the test set and do not measure real customer success.

### Quality baseline (2026-11-14)

In the recorded 2026-11-14 run, **4148 backend tests** passed (3 opt-in skipped, 4 xfailed) plus 147 frontend tests, with **93.71% coverage** on the maintained core (70% minimum). The dialogue path is part of the measured core; the number is not whole-system coverage or the current CI result.

| Evaluation | Result |
|---|---|
| Retrieval (48 bilingual cases) | recall@1/3/10 = 0.875 / 0.979 / 1.000, MRR 0.924 |
| Routing (31 turns over the real graph) | 31/31 passed |
| Answer quality (20 questions, LLM-judged) | 18/20 passed, point coverage 93.8% |

Reproduce with `python scripts/run_retrieval_eval.py` and `python scripts/run_routing_eval.py` (keyless, deterministic), and `python scripts/run_answer_eval.py` (needs an LLM key). Method: [answer-quality evaluation](docs/operations/answer-quality-evaluation.md).

---

## 🗺️ Roadmap

The current portfolio demo focuses on a coherent visitor journey. Shoppers can
change their requirements, ask policy questions, review simulated orders and
return to the same purchase for support. Goods, inventory, payments and refunds
are simulated. Full-order refund is supported for this store's paid orders;
item-level refunds and real shipment tracking are not implemented.

Priorities are to improve comparison and cart editing, make policy eligibility
and its evidence understandable, and keep the original order accessible after a
refresh. The portfolio presentation can explain the execution chain and offer a
clearly marked read-only example. Existing experimental items below remain
conditional on a concrete integration or evaluation need.

- [x] LangGraph StateGraph with 16 nodes + conditional routing
- [x] Intent switch & resume via state stack
- [x] Task terminality guard (executed tasks never suspended or auto-resumed)
- [x] Hybrid retrieval (vector + BM25 + rerank)
- [x] GraphRAG with Neo4j (optional)
- [x] OpenTelemetry tracing + Prometheus metrics
- [x] Routing golden-set and retrieval baseline; runtime dependency lock (`requirements-lock.txt`) and CI checks. See the dated quality results above for their scope and failures.
- [x] Public shopping agent: semantic routing, deterministic virtual-catalog provider, staged quote → order → payment with expected_version CAS + request_key idempotency
- [x] Server-authoritative approval cards assembled from durable rows + provider facts, riding the SSE completion receipt; the card wins over narration
- [x] Order timeline: full event chain rebuilt from authoritative purchase/operation/confirmation rows as a read-only owner-scoped tool
- [x] Shopping-agent evals: guest commerce flow suite + prompt-injection red-team corpus
- [x] FAQ fast path (curated answers skip retrieval)
- [x] Agent tool loop with bounded iterations
- [x] Claim-gated streaming (policy numbers verified before release)
- [x] Cross-session user memory (user_facts + TTL recall cache)
- [x] Human handoff: private login workspace, assigned-agent context, bidirectional human messages, atomic final reply/closure and claimed-session automation pause
- [x] Postgres checkpointer (AsyncPostgresSaver, MemorySaver fallback)
- [x] Prometheus alert rules (SLA / TTFT / claim gate / handoff queue)
- [x] Epoch-scoped cache pyramid (L0 answer / L1 semantic / L2 retrieval)
- [x] Containment proxy and reply-status cohorts (separate from confirmed resolution, DB-bridged gauges)
- [x] 2→N scaling readiness (nginx upstream template + dns_sd multi-replica metrics)
- [x] Graceful shutdown choreography (background refreshers stop before pools close)
- [x] Standalone Agent Store page bundled in-repo (`frontend/`) and deployed as its own unit — the repository is the complete product, backend to UI
- [ ] Fine-tuned intent classifier (replace LLM-based with small specialized model)
- [ ] A/B testing framework for prompt variants
- [ ] Multi-tenant knowledge bases

---

## 🤝 Contributing

PRs welcome! Especially:
- 🐛 Bug fixes — please include a failing test
- ✨ New dialogue node types or slot strategies
- 📚 More GraphRAG use cases (currently: customer service KB)
- 🌍 i18n improvements

Setup instructions, quality gates, and commit/PR conventions are in [CONTRIBUTING.md](CONTRIBUTING.md). For vulnerabilities, follow [SECURITY.md](SECURITY.md) — do not open public issues for security reports. By participating in this project you agree to uphold the [Code of Conduct](CODE_OF_CONDUCT.md). Notable changes are documented in [CHANGELOG.md](CHANGELOG.md).

---

## 📜 License

[MIT](LICENSE) — free for personal and commercial use.

If this project helped you, please ⭐ star the repo — it helps others discover it.

---

## 📬 Contact

- 💼 **Portfolio**: [benluo.art](https://benluo.art)
- 🐙 **GitHub**: [@Bensonluo](https://github.com/Bensonluo)
- 💬 **Issues**: [GitHub Issues](https://github.com/Bensonluo/agent_stores/issues)

---

## 🇨🇳 中文说明

**Agent Store — 购物与售后 Agent 演示** — 在同一段对话中描述需求、比较商品、试算组合、查看报价，并咨询订单和退货政策。商品、库存、订单、付款和退款均为模拟，不会发生真实扣款；下单和模拟付款分别需要确认。系统结合服务端交易状态、知识检索与人工衔接，展示跨流程的连续体验。

### 核心亮点

- **模拟购物流程**:开放需求 → 类目映射 → 工具循环(20 步 / 30 次 LLM 调用双预算),报价、下单与模拟付款分阶段处理并分别确认；使用版本校验和幂等键核对不确定结果。
- **购物需求与对比**:记录预算和需求，比较服务端提供的商品规格；已识别的必要条件无法核实时可提示用户检查，并非所有自然语言条件都能可靠映射。
- **组合方案预览**:服务端计算商品金额和预算，选择方案时保留已有购物车；报价过期需重新计算后再确认。
- **需求与事实核对** 可以说明使用对象、预算和必要条件。目录匹配、可能冲突与待核实分别展示，用途推断仅供参考。勾选两至三款后按 SKU 核对当前规格和价格。
- **跨流程与售后** 选购时可同时查旧订单和问政策。若选购必须满足政策条件，仅有通用条款还不能证明商品符合。中断后恢复的退款仍需单独确认。旧订单待付款时也可开始新的购物车。符合条件的已付款订单支持整单模拟退款，政策有可用依据时可展示来源，依据不足时应说明。
- **确定性虚拟目录**:SKU 事实按纯函数从稳定地址空间按需投影,SQLite 只存交易与 delta;每轮最多呈现 5 个 typed SKU
- **检索韧性三态**:空知识库如实回答「未找到」而非假报服务中断;切换 embedding 供应商后维度漂移自动检测——空库按新维度重建、非空库给出含两个维度值与修复路径的明确报错;运行中 collection 被删(卷清/误操作)时,搜索与写入各获得一次闩锁对账重试,无需重启进程
- **MCP 服务器**:商店事实层内建 Model Context Protocol 面(Streamable HTTP):只读工具(search/详情/类目/目录导览)直答,写工具(加购→报价→下单→沙箱支付)带确认门控,结构化 request_key 幂等——任何 MCP 宿主可直接对话本店
- **服务端权威卡片**:审批卡字段来自持久行 + provider 事实,与模型口述冲突时以卡为准
- **订单时间线**:从权威行重建购物车版本、报价 TTL、下单、付款与幂等回执的全链事件,只读且 owner-scoped
- **LangGraph StateGraph 对话图**:16 节点编排(安全检查 → 意图识别 → 意图切换 → 路由 → 槽位/工具/FAQ/RAG/Agent → 生成 → 转人工)
- **业务意图分类**:5 种任务型(退款/退货/订单查询/物流追踪/投诉)+ 知识型 + 对话型 + 元意图
- **五路路由**:task → 槽位收集 → 工具执行;faq → 策展命中直出;rag → 检索生成;agent → 工具循环;direct → LLM 直答
- **多轮槽位收集**:正则提取 + 短消息回退,缺槽追问
- **Function Calling**:ToolRegistry + 5 个 Mock 工具 + Agent 工具循环
- **意图切换与恢复**:State Stack 推栈保存/弹栈恢复;已执行任务为终态,不再挂起或自动恢复(防止二次执行)
- **声明门控流式输出**:句子缓冲 + 策展事实校验,越界声明拦截/改写后才放出
- **跨会话用户记忆**:user_facts 长期画像 + TTL 召回缓存
- **人工接续**:情绪/复杂度触发工单，登录后私人咨询、客服领取与双向消息、最终说明和关闭同事务；接单后暂停机器人，旧共享 Demo 仅原历史和行政关闭
- **GraphRAG**:Neo4j 知识图谱 + Text-to-Cypher + 社区发现
- **混合检索**:向量 + BM25 → RRF 融合 → Cross-Encoder 重排序
- **全链路可观测**:OpenTelemetry + Prometheus 指标(TTFT/时长/结果)+ SLA/策略门控告警规则
- **缓存金字塔**:L0 答案缓存 / L1 语义缓存 / L2 检索结果缓存,KB epoch 轮换整体失效,无逐键驱逐
- **自动处理率 KPI（containment rate）**:北极星指标,无转人工工单且无差评的会话占比;口径是「未升级」,不等同「已解决」;Prometheus DB 桥接 gauge
- **横向扩展就绪**:单机即节点模板(compose 端口段 + nginx upstream + dns_sd 多副本抓取),2→N 不重构
- **Checkpoint 持久化**:LangGraph Postgres Checkpointer(本地降级 MemorySaver)

### 快速开始

```bash
git clone https://github.com/Bensonluo/agent_stores.git
cd agent_stores
cp .env.example .env  # 填入 GLM_API_KEY
docker compose up -d
```

带界面一条命令起全栈（品牌页 + API + 商城 provider + 数据库）：

```bash
docker compose -f docker-compose.fullstack.yml up -d
# Agent Store 页面: http://localhost:3000
```

**环境要求**：macOS / Linux（CI 验证）+ Docker Compose v2；回环端口 API `8000–8003`、PostgreSQL `5432`、Redis `6379`、Qdrant `6333/6334`、Neo4j `7474/7687`，`monitoring` profile 追加 Prometheus `9090` 与 Grafana `3001`（全部只绑 `127.0.0.1`，不对外暴露）；`.env` 至少一个 LLM key（默认 `GLM_API_KEY`）；快速开始路径用 GLM key 做向量（`EMBEDDING_PROVIDER=glm`），离线免 key 方案需 `pip install -e ".[local]"`（6 GB+ torch）；本地开发 / 测试 / MCP 示例需 Python ≥ 3.11。请先 `cp .env.example .env` 再启动 —— 缺省时 Compose 会把 `EMBEDDING_PROVIDER` 置为 `local`，而 API 镜像不带 torch。

访问 http://localhost:8000/docs 查看 API 文档。

**在线演示**：[benluo.art/store/](https://benluo.art/store/) — 无需注册，中英文均可对话。

**[主分支历史 CI 记录](https://github.com/Bensonluo/agent_stores/actions/runs/52012409113)** 中，Python 测试 9,420 项通过、3 项失败、10 项跳过、6 项预期失败，代码检查和依赖审计也有失败项。对话农场共 16 类、250 个合成场景、635 个脚本步骤。报告区分实际运行、离线重判和未执行项。题库规模不能代表真实用户成功率。

**更新记录**：重要变更见 [CHANGELOG.md](CHANGELOG.md)；常用命令 `make help` 一键查看。

> 部署与接入：默认启动单 API 实例；企业业务接口通过 ToolRegistry 接入，鉴权、数据留存、监控与副本按部署环境配置。多租户知识隔离列在路线图，当前验证结果见 Testing & Quality。
