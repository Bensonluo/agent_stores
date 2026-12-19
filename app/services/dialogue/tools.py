"""
Tool definitions and registry for Function Calling.

Provides mock tool handlers for customer service operations
(refund, order query, shipping tracking, etc.) that simulate
real API responses. Mock orders record their owner so tools
enforce per-user authorization (no cross-customer access), and
irreversible actions (refund / return) are flagged to require
explicit user confirmation before execution.
"""

import inspect
import logging
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from app.services.dialogue.action_ledger import ActionLedger

from app.models.enums.intent import TASK_INTENTS  # noqa: F401 (re-exported)

logger = logging.getLogger(__name__)

# Refunds above this amount skip auto-processing and escalate to a human.
REFUND_AUTO_THRESHOLD = 1000.00

# Risk tiers. A tool's tier is a declaration of what it can do, used to
# decide which tools a session may even be OFFERED at a given moment; the
# confirmation gate decides whether a call may RUN. Two layers, because a
# prompt-level filter is an experience optimisation while the boundary
# check is the security edge — a model that hallucinates a financial
# tool call must still be stopped by the second.
TIER_READ = "read"  # looks something up; changes nothing
TIER_WRITE = "write"  # changes state; reversible or low-stakes
TIER_FINANCIAL = "financial"  # moves money; irreversible, confirmation-gated
RISK_TIERS = (TIER_READ, TIER_WRITE, TIER_FINANCIAL)

# Ordered by severity; a session allowed a tier is allowed every lower one.
_TIER_RANK = {TIER_READ: 0, TIER_WRITE: 1, TIER_FINANCIAL: 2}


@dataclass
class ToolDefinition:
    """Definition of a callable tool."""

    name: str
    intent: str
    description: str
    required_slots: list[str]
    # Sync (local mocks) or async (remote MCP tools — coroutines are
    # awaited by ToolRegistry.execute via inspect.isawaitable).
    handler: Callable[[dict[str, Any]], Any]
    # Irreversible actions ask the user for explicit confirmation before
    # the handler runs (Sierra/Fin-style confirmation gate).
    requires_confirmation: bool = False
    # JSON Schema for the function-calling API (LLM agent mode). When
    # None the tool is only reachable via the slot-filling pipeline.
    parameters_schema: dict[str, Any] | None = None
    # Read-only authorization, repeated before a durable receipt is read.
    authorize: Callable[[dict[str, Any]], Any] | None = None
    # Declared risk (read | write | financial). Defaults to the tier the
    # other fields imply, so an undeclared tool is classified from its
    # confirmation flag rather than silently treated as safe: a tool that
    # requires confirmation is at least a write. Declared explicitly when
    # the tool moves money.
    risk_tier: str = ""
    # When False the tool is never offered to the agent loop (slot
    # pipeline only). Declared, not inferred: a future tool that is both
    # schema-bearing and dangerous can be kept out of the prompt without
    # removing its schema.
    agent_visible: bool = True
    # Result contract (T3): when set, every handler outcome is validated
    # against this model before it can be served or persisted. A mismatch
    # is refused as tool_schema_mismatch — an unvalidated half-response
    # must never reach the model as fact. Optional: existing tools keep
    # today's behaviour until they declare a contract.
    result_model: type[BaseModel] | None = None

    def __post_init__(self) -> None:
        if not self.risk_tier:
            self.risk_tier = TIER_WRITE if self.requires_confirmation else TIER_READ
        if self.risk_tier not in RISK_TIERS:
            raise ValueError(f"{self.name}: unknown risk tier {self.risk_tier!r}")
        if self.risk_tier == TIER_FINANCIAL and not self.requires_confirmation:
            raise ValueError(f"{self.name}: a financial tool must require confirmation")
        if self.risk_tier == TIER_READ and self.requires_confirmation:
            raise ValueError(f"{self.name}: a read-only tool cannot require confirmation")


@dataclass
class ToolResult:
    """Result from tool execution."""

    success: bool
    data: dict[str, Any]
    message: str = ""
    execution_status: str | None = None
    action_id: str | None = None
    replayed: bool = False


SCHEMA_MISMATCH_STATUS = "tool_schema_mismatch"


def _enforce_result_contract(tool: ToolDefinition, result: ToolResult) -> ToolResult:
    """Validate a handler outcome against the tool's declared result model.

    Three outcomes: no contract → pass-through unchanged; contract holds →
    pass-through with an ``ok`` count; mismatch → the result is refused
    (success=False, empty data, ``tool_schema_mismatch``) so an upstream
    shape drift serves a fixed refusal instead of half-truths the model
    would read as fact. Optional fields stay optional — only required
    fields and types are strict.
    """
    from app.services.agent.metrics import TOOL_RESULT_VALIDATION

    model = getattr(tool, "result_model", None)
    if model is None:
        return result
    if not result.success:
        # A failed call already carries its own honest refusal; the
        # contract governs successful payloads.
        TOOL_RESULT_VALIDATION.labels(outcome="skipped_failed").inc()
        return result
    try:
        model.model_validate(result.data)
    except ValidationError as exc:
        TOOL_RESULT_VALIDATION.labels(outcome="mismatch").inc()
        logger.warning(
            "Tool result contract mismatch for %s: %s",
            tool.name,
            exc.errors()[0].get("type", "validation_error") if exc.errors() else "invalid",
        )
        return ToolResult(
            success=False,
            data={},
            message=f"{tool.name} returned an unexpected response shape; please retry",
            execution_status=SCHEMA_MISMATCH_STATUS,
        )
    TOOL_RESULT_VALIDATION.labels(outcome="ok").inc()
    return result


class ToolRegistry:
    """Registry of available tools for Function Calling."""

    def __init__(self, *, action_ledger: "ActionLedger | None" = None) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self.action_ledger = action_ledger

    @property
    def durable_actions(self) -> bool:
        return self.action_ledger is not None

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.intent] = tool

    def get_tool_for_intent(self, intent: str) -> ToolDefinition | None:
        return self._tools.get(intent)

    def get_tool_by_name(self, name: str) -> ToolDefinition | None:
        """Look up a tool by its function name (LLM tool_call target)."""
        for tool in self._tools.values():
            if tool.name == name:
                return tool
        return None

    def exportable_tools(self) -> list[ToolDefinition]:
        """Tools carrying a ``parameters_schema`` (agent-reachable)."""
        return [tool for tool in self._tools.values() if tool.parameters_schema is not None]

    def visible_tools(self, max_tier: str = TIER_FINANCIAL) -> list[ToolDefinition]:
        """Agent-reachable tools whose risk tier is at or below ``max_tier``.

        The prompt-level half of risk tiering: which tools a session may
        even be OFFERED right now. A session in a degraded or read-only
        moment passes ``TIER_READ`` and the model never sees a write it
        should not be tempted by. This is an experience optimisation, not
        the security edge — ``execute`` re-checks the tier regardless of
        what the model was shown.
        """
        if max_tier not in _TIER_RANK:
            raise ValueError(f"unknown risk tier {max_tier!r}")
        ceiling = _TIER_RANK[max_tier]
        return [
            tool
            for tool in self._tools.values()
            if tool.parameters_schema is not None
            and tool.agent_visible
            and _TIER_RANK[tool.risk_tier] <= ceiling
        ]

    def to_function_schemas(self, names: set[str] | None = None) -> list[dict[str, Any]]:
        """Export agent-reachable tools as OpenAI function schemas.

        Only tools carrying a ``parameters_schema`` are exported — a
        tool without one stays reachable via the slot-filling pipeline
        only, keeping agent scope explicit. ``names`` (when given)
        restricts the export to those tool names — the two-stage
        selection layer's narrowed candidate list; ``None`` exports all
        as before, which is also the recall-miss fallback.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters_schema,
                },
            }
            for tool in self._tools.values()
            if tool.parameters_schema is not None and (names is None or tool.name in names)
        ]

    async def execute(
        self,
        intent: str,
        args: dict[str, Any],
        user_id: int | None = None,
        session_id: int | None = None,
        language: str | None = None,
        *,
        action_id: str | None = None,
        execution_scope: str | None = None,
        allow_new: bool = True,
        _lookup_only: bool = False,
        confirmed: bool = False,
    ) -> ToolResult:
        """Run the handler for ``intent`` with per-user authorization.

        ``confirmed`` is the caller's explicit statement that the user
        has already said yes to this exact action this turn. A financial
        tool refuses to run without it — see the risk-tier boundary below.

        The caller's ``user_id`` (from the authenticated session, not the
        request body) is injected into the handler args so order-scoped
        tools can verify ownership; ``session_id`` follows the same
        server-truth doctrine for tools that scope work to the ongoing
        conversation (e.g. the handoff ticket). ``language`` too: reply
        copy must follow the user's own message language (detected
        server-side), never a model-supplied claim.
        """
        tool = self._tools.get(intent)
        if not tool:
            return ToolResult(success=False, data={}, message=f"No tool for intent: {intent}")
        call_args = dict(args)
        call_args.pop("_durable_action_id", None)
        if self.action_ledger is not None and tool.requires_confirmation:
            for reserved in ("action_id", "operation_id", "execution_scope", "idempotency_key"):
                call_args.pop(reserved, None)
        if user_id is not None:
            # Identity is server truth: a forged user_id inside LLM- or
            # request-supplied args must never override the authenticated
            # caller (the agent loop passes model-generated args through).
            call_args["user_id"] = user_id
        else:
            # Anonymous callers get no identity at all — strip any
            # supplied one instead of trusting it.
            call_args.pop("user_id", None)
        if session_id is not None:
            # Same server-truth doctrine as user_id: the conversation id
            # comes from the authenticated session, never from
            # model-supplied args.
            call_args["session_id"] = session_id
        else:
            call_args.pop("session_id", None)
        if language is not None:
            call_args["language"] = language
        else:
            # Strip model-supplied language claims — the caller decides
            # the reply language from the user's own message.
            call_args.pop("language", None)
        if self.action_ledger is not None and tool.requires_confirmation:
            from app.services.dialogue.action_ledger import ActionBinding

            if not isinstance(session_id, int) or not isinstance(user_id, int):
                return ToolResult(False, {}, execution_status="confirmation_required")
            try:
                binding = ActionBinding(
                    action_id=action_id or "",
                    session_id=session_id,
                    user_id=user_id,
                    scope=execution_scope or str(session_id),
                    tool_name=tool.name,
                    arguments={
                        key: value
                        for key, value in call_args.items()
                        if key not in {"user_id", "session_id", "language"}
                    },
                )
            except (TypeError, ValueError):
                return ToolResult(False, {}, execution_status="confirmation_required")
            if tool.authorize is not None:
                try:
                    checked = tool.authorize(call_args)
                    if inspect.isawaitable(checked):
                        await checked
                except Exception:
                    return ToolResult(False, {}, execution_status="conflict", action_id=action_id)

            async def invoke() -> dict[str, Any]:
                # Do not catch provider exceptions here: a timeout/exception
                # after dispatch is uncertain, not a confirmed business failure.
                call_args["idempotency_key"] = binding.action_id
                call_args["_durable_action_id"] = binding.action_id
                value = tool.handler(call_args)
                if inspect.isawaitable(value):
                    value = await value
                result = value if isinstance(value, ToolResult) else ToolResult(True, value, "OK")
                if (
                    type(result.success) is not bool
                    or not isinstance(result.data, dict)
                    or not isinstance(result.message, str)
                ):
                    raise ValueError("Invalid tool result")
                # Contract check rides the ledger path too: a mismatch raises
                # inside invoke(), which the ledger treats as an unsettled
                # execution (blocked, never replayed) — the correct outcome
                # for a result whose shape the contract refuses.
                _enforce_result_contract(tool, result)
                return {"success": result.success, "data": result.data, "message": result.message}

            outcome = (
                await self.action_ledger.lookup(binding)
                if _lookup_only
                else await self.action_ledger.execute_once(binding, invoke, allow_new=allow_new)
            )
            saved = outcome.result
            if (
                outcome.status == "completed"
                and isinstance(saved, dict)
                and type(saved.get("success")) is bool
                and isinstance(saved.get("data"), dict)
                and isinstance(saved.get("message"), str)
            ):
                return ToolResult(
                    saved["success"],
                    saved["data"],
                    saved["message"],
                    "completed",
                    binding.action_id,
                    outcome.replayed,
                )
            return ToolResult(
                False,
                {},
                execution_status="unknown" if outcome.status == "completed" else outcome.status,
                action_id=binding.action_id,
                replayed=outcome.replayed,
            )
        if _lookup_only:
            return ToolResult(
                False, {}, execution_status="confirmation_required", action_id=action_id
            )
        # Risk-tier boundary: the security edge behind the prompt-level
        # filter. A financial tool runs only when the caller states the
        # user has confirmed this exact action this turn. The confirmation
        # node passes confirmed=True after resolving a staged action; any
        # other caller — a hallucinated agent tool call, a direct handler
        # invocation — is refused here even if the model was shown the
        # schema. Checked regardless of ledger wiring: the ledger makes
        # execution durable, this makes it gated. (The action id is NOT
        # the signal: it is a ledger concept, and a deployment without a
        # ledger still confirms refunds legitimately.) The tier is read
        # the way ToolDefinition infers it, so a stand-in tool that
        # predates the field is classified, not trusted by default.
        tier = getattr(tool, "risk_tier", "") or (
            TIER_WRITE if getattr(tool, "requires_confirmation", False) else TIER_READ
        )
        if tier == TIER_FINANCIAL and not confirmed:
            return ToolResult(
                success=False,
                data={},
                message=f"{tool.name} moves money and requires an explicit confirmation first",
                execution_status="confirmation_required",
            )
        try:
            result = tool.handler(call_args)
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, ToolResult):
                result = ToolResult(success=True, data=result, message="OK")
            return _enforce_result_contract(tool, result)
        except Exception as e:
            return ToolResult(success=False, data={}, message=str(e))

    async def lookup_action(
        self,
        intent: str,
        args: dict[str, Any],
        *,
        user_id: int | None,
        session_id: int | None,
        language: str | None,
        action_id: str | None,
        execution_scope: str | None,
        confirmed: bool = False,  # noqa: ARG002 - accepted so callers can pass one options dict
    ) -> ToolResult:
        """Read a durable receipt without dispatching. Never executes, so a
        ``confirmed`` flag is accepted and ignored: a lookup cannot run
        anything, confirmed or not."""
        return await self.execute(
            intent,
            args,
            user_id,
            session_id,
            language,
            action_id=action_id,
            execution_scope=execution_scope,
            _lookup_only=True,
        )


# ── Demo order store ───────────────────────────────────────────────────────
#
# Keys are order IDs; each order records its owner so tools can enforce
# per-user authorization. Anonymous callers (no user_id) pass through in
# demo mode; once real auth lands, every request carries a user_id.

MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "ORD1001": {
        "user_id": 1,
        "status": "shipped",
        "items": ["Item A x1", "Item B x2"],
        "total_amount": 598.00,
        "created_at": "2024-12-15 10:30:00",
        "estimated_delivery": "2024-12-20",
    },
    "ORD1002": {
        "user_id": 1,
        "status": "completed",
        "items": ["Item C x1"],
        "total_amount": 199.00,
        "created_at": "2024-12-10 09:00:00",
        "estimated_delivery": "delivered",
    },
    "ORD2001": {
        "user_id": 2,
        "status": "shipped",
        "items": ["Item D x1"],
        "total_amount": 899.00,
        "created_at": "2024-12-16 14:20:00",
        "estimated_delivery": "2024-12-21",
    },
    "ORD3001": {
        "user_id": 3,
        "status": "delivered",
        "items": ["Item E x1 (high value)"],
        "total_amount": 1299.00,
        "created_at": "2024-12-12 11:00:00",
        "estimated_delivery": "delivered",
    },
}


def _owned_order(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch an order while enforcing ownership.

    Raises:
        LookupError: order does not exist.
        PermissionError: order belongs to another user (reported as
            "not found or no access" so existence is not leaked).
    """
    order_id = str(args.get("order_id", ""))
    order = MOCK_ORDERS.get(order_id)
    if order is None:
        raise LookupError(f"Order {order_id} not found — double-check the order number")
    caller_id = args.get("user_id")
    if caller_id and order["user_id"] and caller_id != order["user_id"]:
        raise PermissionError("Order not found or not accessible")
    return order


# ── Mock handlers ──────────────────────────────────────────────────────────

# An order id is a single alphanumeric token containing at least one digit —
# demo store ids look like ORD1001, commerce-provider ids like
# o_<uuid4 hex>. Natural-language text ("Tune them out") must never reach a
# staged irreversible action: the 2026-10-28 demo session showed the agent
# accepting a dismissive phrase as an order number and staging a refund
# confirmation around it.
_ORDER_ID_TOKEN = re.compile(r"^[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*$")


def valid_order_id_token(value: object) -> bool:
    """True when ``value`` is shaped like an order id token.

    Accepts both demo (ORD1001) and provider (o_ + 32 hex) formats; rejects
    multi-word phrases, empty strings and digit-free tokens.
    """
    text = str(value or "").strip()
    return bool(text) and _ORDER_ID_TOKEN.fullmatch(text) is not None


def mock_refund(args: dict[str, Any]) -> dict[str, Any]:
    order_id = str(args.get("order_id", ""))
    # Store purchases live in the authoritative commerce system, not this
    # demo store: refuse cleanly and point the operator at the commerce
    # refund flow instead of surfacing a confusing "not found".
    if order_id.startswith(("o_", "mo_", "pay_", "mp_", "ref_", "mr_")):
        return {
            "status": "reroute",
            "order_id": order_id,
            "message": (
                "This is a store purchase id. Store orders are refunded by the "
                "shopping lane's authoritative refund flow (commerce_refund_order) "
                "after the customer's fresh confirmation — do not retry this tool "
                "with that id."
            ),
        }
    order = _owned_order(args)
    amount = order["total_amount"]
    if amount > REFUND_AUTO_THRESHOLD:
        return {
            "status": "escalated",
            "order_id": order.get("order_id", args.get("order_id", "")),
            "amount": amount,
            "message": "Refund above the auto-processing limit (¥1000); human review is required and no refund has been issued.",
        }
    return {
        "status": "success",
        "refund_id": f"RF{random.randint(100000, 999999)}",
        "order_id": args.get("order_id", ""),
        "reason": args.get("reason", ""),
        "amount": amount,
        "estimated_days": "3-5 business days",
    }


def mock_return(args: dict[str, Any]) -> dict[str, Any]:
    order = _owned_order(args)
    return {
        "status": "success",
        "return_id": f"RT{random.randint(100000, 999999)}",
        "order_id": args.get("order_id", ""),
        "reason": args.get("reason", ""),
        "amount": order["total_amount"],
        "return_method": "courier pickup",
        "estimated_days": "5-7 business days",
    }


def mock_query_order(args: dict[str, Any]) -> dict[str, Any]:
    order = _owned_order(args)
    return {
        "order_id": args.get("order_id", ""),
        "status": order["status"],
        "items": order["items"],
        "total_amount": order["total_amount"],
        "created_at": order["created_at"],
        "estimated_delivery": order["estimated_delivery"],
    }


def mock_track_shipping(args: dict[str, Any]) -> dict[str, Any]:
    order = _owned_order(args)
    return {
        "order_id": args.get("order_id", ""),
        "carrier": "SF Express",
        "tracking_number": f"SF{random.randint(1000000000, 9999999999)}",
        "status": "in_transit",
        "current_location": "Beijing sorting center",
        "estimated_delivery": order["estimated_delivery"],
        "updates": [
            {"time": "12-18 08:00", "desc": "Departed Shanghai facility"},
            {"time": "12-18 14:30", "desc": "Arrived at Beijing sorting center"},
        ],
    }


def mock_complaint(args: dict[str, Any]) -> dict[str, Any]:
    # Optional order references must be token-shaped: a natural-language
    # phrase the model lifted as "order_id" (same failure family as the
    # 2026-10-28 refund staging incident) would persist into the human
    # agent's ticket view as noise. Drop it; the ticket keeps working
    # without an order link.
    order_id = str(args.get("order_id") or "")
    if order_id and not valid_order_id_token(order_id):
        logger.info("complaint: dropping malformed order_id %r", order_id)
        order_id = ""
    return {
        "status": "success",
        "complaint_id": f"CP{random.randint(100000, 999999)}",
        "category": args.get("category", ""),
        "description": args.get("description", ""),
        "order_id": order_id,
        "assigned_to": "Agent Li",
        "estimated_response": "24h",
    }


def mock_get_recent_orders(args: dict[str, Any]) -> dict[str, Any]:
    """List the caller's own orders, newest first.

    The user_id is injected server-side by ToolRegistry.execute — the
    model never supplies it, so the listing is isolated per customer by
    construction. Industry baseline (阿里小蜜/Intercom Fin): the bot
    resolves "my order" from the account instead of asking for an
    order number first.
    """
    user_id = args.get("user_id")
    if not user_id:
        return {"orders": [], "count": 0, "message": "Not signed in — cannot list your orders."}
    orders = [
        {
            "order_id": order_id,
            "status": order["status"],
            "items": order["items"],
            "total_amount": order["total_amount"],
            "created_at": order["created_at"],
        }
        for order_id, order in MOCK_ORDERS.items()
        if order["user_id"] == user_id
    ]
    orders.sort(key=lambda order: order["created_at"], reverse=True)
    return {"orders": orders, "count": len(orders)}


def mock_catalog_stats(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic store-overview numbers, straight from the catalog.

    2026-10-28 demo: asked how many categories the store carries, the
    agent answered「160多」from priors (actual: 151) — with no catalog
    tool in the registry, every store-size question was a pure
    hallucination surface. This handler grounds those answers in the
    provider's real deterministic taxonomy (the same module the
    commerce lanes read), so mock-lane and provider-lane numbers can
    never drift apart. Read-only, caller-independent (no user_id use):
    catalog facts are public store facts.
    """
    from app.commerce_provider.catalog import (
        BRAND_COUNT,
        CATEGORIES,
        EXTRA_MODEL_ATTRIBUTES,
        EXTRA_MODELS_PER_PAIR,
        MODELS_PER_PAIR,
        TOTAL_SKUS,
        VARIANTS_PER_MODEL,
    )

    del args  # no parameters; the stats are whole-store facts
    domain_counts = Counter(spec.domain for spec in CATEGORIES)
    # First category name per domain, in catalog order: a deterministic
    # sample spanning the whole taxonomy without dumping 151 names.
    first_per_domain: dict[str, str] = {}
    for spec in CATEGORIES:
        first_per_domain.setdefault(spec.domain, spec.name)
    return {
        "category_count": len(CATEGORIES),
        "domain_count": len(domain_counts),
        "brand_count": BRAND_COUNT,
        "models_per_brand": MODELS_PER_PAIR,
        "variants_per_model": VARIANTS_PER_MODEL,
        "skus_per_category": BRAND_COUNT * MODELS_PER_PAIR * VARIANTS_PER_MODEL,
        "total_skus": TOTAL_SKUS
        + len(EXTRA_MODEL_ATTRIBUTES) * BRAND_COUNT * EXTRA_MODELS_PER_PAIR * VARIANTS_PER_MODEL,
        "catalog_note": "models_per_brand and skus_per_category describe the base grid; monitor, headphone and keyboard include additional models.",
        "domains": [
            {"domain": domain, "category_count": count, "example": first_per_domain[domain]}
            for domain, count in domain_counts.items()
        ],
    }


def create_default_tool_registry(*, action_ledger: "ActionLedger | None" = None) -> ToolRegistry:
    """Create and populate registry with all mock tools."""
    registry = ToolRegistry(action_ledger=action_ledger)
    for tool in DEFAULT_TOOLS:
        registry.register(tool)
    return registry


def create_knowledge_tool(hybrid_search: Any) -> ToolDefinition:
    """Read-only KB search tool for the LLM agent loop.

    The default registry is purely transactional; mid-task policy
    questions (「退货超过 7 天还能退吗」 while a return is staged) had no
    grounded source, so the loop answered from model priors — a
    documented hallucination surface the claim gate only catches after
    the fact. This tool exposes the same hybrid search the RAG leg
    uses. Read-only and fail-open: an outage returns a structured
    message the model can act on, never a dead loop. The factory wires
    it only when a hybrid search is available (ChatServiceFactory).
    """

    async def _search_kb(args: dict[str, Any]) -> dict[str, Any]:
        from app.services.chat.citations import citations_from_documents
        from app.services.retrieval.vector_base import VectorSearchRequest, retrieval_acl_scope

        query = str(args.get("query", "")).strip()
        if not query:
            return {"results": [], "count": 0, "message": "missing search keywords"}
        try:
            # Same server-injected ACL scope as the main retrieval path
            # (review 2026-09-26 #1): the agent's search must not become
            # the one route into the KB that bypasses the caller's scope.
            hits = await hybrid_search.search(
                VectorSearchRequest(query=query, top_k=3, acl_filters=retrieval_acl_scope())
            )
        except Exception:  # noqa: BLE001 - fail-open, agent keeps serving
            logger.warning("Knowledge tool search failed", exc_info=True)
            return {
                "results": [],
                "count": 0,
                "message": "knowledge search temporarily unavailable; answer from confirmed information or offer human handoff",
            }
        results = [
            {
                "content": str(hit.content),
                "score": round(float(getattr(hit, "score", 0.0)), 4),
            }
            for hit in hits
        ]
        citations = citations_from_documents(
            [
                {"document_id": hit.document_id, "content": hit.content, "metadata": hit.metadata}
                for hit in hits
            ]
        )
        return {"results": results, "count": len(results), "citations": citations}

    return ToolDefinition(
        name="search_knowledge_base",
        # Registry key only — deliberately not a dialogue intent, so the
        # slot pipeline can never route here; this tool exists for the
        # agent loop to ground policy claims mid-task (same doctrine as
        # get_recent_orders).
        intent="knowledge_search",
        description=(
            "搜索客服知识库（退货/退款政策、运费规则、保修条款等）。"
            "回答政策或规则类问题时必须先调用此工具获取依据。"
        ),
        required_slots=["query"],
        handler=_search_kb,
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索关键词或完整问题",
                },
            },
            "required": ["query"],
        },
    )


def create_escalate_tool(handoff_service: Any) -> ToolDefinition:
    """Route an unresolvable case to a human, from inside the loop.

    The agent loop's outcome set had no escalation path: a task the
    model could not resolve (failed tool, out-of-policy request) was
    still "answered", with only the claim gate catching fabricated
    resolutions after the fact. This tool hands the conversation to the
    SLA queue (same HandoffService the intent-routed handoff node uses,
    same session-dedup semantics) so the fastest resolution path for an
    unsolvable case is one tool call away. session_id/user_id are
    injected server-side by the registry. A ticket-persistence failure
    returns a failed ToolResult so audit and user-facing copy agree.
    """

    async def _escalate(args: dict[str, Any]) -> ToolResult:
        from app.services.dialogue.funnel_metrics import LAYER_HANDOFF, record_funnel_layer
        from app.services.dialogue.i18n import (
            HANDOFF_ACK,
            HANDOFF_NO_TICKET,
            HANDOFF_QUEUE,
            LANG_EN,
            LANG_ZH,
        )

        # Registry-injected server truth (see ToolRegistry.execute): zh
        # unless the caller detected an EN turn. Anything else a model
        # might smuggle into args falls back to zh.
        lang = args.get("language")
        if lang not in (LANG_ZH, LANG_EN):
            lang = LANG_ZH

        session_id = args.get("session_id")
        if session_id is None:
            # No authenticated conversation to attach the ticket to —
            # structured degradation, not an exception.
            return ToolResult(
                success=False,
                data={"ticket_id": None, "queue_position": None, "reused": False},
                message=HANDOFF_NO_TICKET[lang],
            )
        result = await handoff_service.create_ticket_for_session(
            session_id=session_id,
            user_id=args.get("user_id"),
            reason="agent",
            context={"source": "agent_tool"},
        )
        # Agent escalations must count toward the handoff funnel layer —
        # otherwise the handoff share (containment inverse) undercounts.
        record_funnel_layer(LAYER_HANDOFF)
        if result.get("ticket_id") is None:
            return ToolResult(success=False, data=result, message=HANDOFF_NO_TICKET[lang])
        # Compose from the shared bilingual handoff pairs — the tool layer
        # must never carry its own zh-only copy (an EN user's tool message
        # leaked 转人工 phrasing into the agent loop, review-doc residual
        # 2026-10-03). No new templates: ACK carries the ticket id, QUEUE
        # the position; a missing position just drops the second clause.
        ack = HANDOFF_ACK[lang].format(ticket_id=result.get("ticket_id"))
        position = result.get("queue_position")
        if position:
            message = (
                f"{ack}，{HANDOFF_QUEUE[lang].format(queue_position=position)}。"
                if lang == LANG_ZH
                else f"{ack}, {HANDOFF_QUEUE[lang].format(queue_position=position)}."
            )
        else:
            message = f"{ack}。"
        return ToolResult(success=True, data={**result, "message": message})

    return ToolDefinition(
        name="escalate_to_human",
        # Registry key only — deliberately not a dialogue intent, so the
        # slot pipeline can never route here; escalation is an agent-loop
        # decision (same doctrine as knowledge_search).
        intent="agent_escalate",
        description=(
            "将当前对话转接人工客服。当工具调用无法解决用户问题、"
            "请求超出自动服务范围或用户情绪明显不满时调用此工具。"
        ),
        required_slots=[],
        handler=_escalate,
        # No model-supplied parameters: the session identity is injected
        # server-side, so the ticket always belongs to the real caller.
        parameters_schema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    )


DEFAULT_TOOLS: list[ToolDefinition] = [
    ToolDefinition(
        name="process_refund",
        intent="refund",
        description="处理退款申请。仅限用户本人的订单；执行前必须先向用户确认。",
        required_slots=["order_id", "reason"],
        handler=mock_refund,
        requires_confirmation=True,
        risk_tier=TIER_FINANCIAL,
        authorize=_owned_order,
        parameters_schema={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "订单号，例如 ORD1001",
                },
                "reason": {
                    "type": "string",
                    "description": "退款原因，用用户原话概括",
                },
            },
            "required": ["order_id", "reason"],
        },
    ),
    ToolDefinition(
        name="process_return",
        intent="return",
        description="处理退货申请。仅限用户本人的订单；执行前必须先向用户确认。",
        required_slots=["order_id", "reason"],
        handler=mock_return,
        requires_confirmation=True,
        risk_tier=TIER_FINANCIAL,
        authorize=_owned_order,
        parameters_schema={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "订单号，例如 ORD1001",
                },
                "reason": {
                    "type": "string",
                    "description": "退货原因，用用户原话概括",
                },
            },
            "required": ["order_id", "reason"],
        },
    ),
    ToolDefinition(
        name="query_order_status",
        intent="query_order",
        description="查询订单状态（状态、商品、金额、预计送达）。",
        required_slots=["order_id"],
        handler=mock_query_order,
        parameters_schema={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "订单号，例如 ORD1001",
                },
            },
            "required": ["order_id"],
        },
    ),
    ToolDefinition(
        name="track_shipping",
        intent="track_shipping",
        description="查询订单的物流配送信息。",
        required_slots=["order_id"],
        handler=mock_track_shipping,
        parameters_schema={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "订单号，例如 ORD1001",
                },
            },
            "required": ["order_id"],
        },
    ),
    ToolDefinition(
        name="submit_complaint",
        intent="complaint",
        description="提交投诉工单。",
        required_slots=["category", "description"],
        handler=mock_complaint,
        # Creates a durable ticket: a write, though it moves no money.
        risk_tier=TIER_WRITE,
        parameters_schema={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "投诉分类，如：物流/商品质量/服务态度",
                },
                "description": {
                    "type": "string",
                    "description": "投诉内容描述",
                },
                "order_id": {
                    "type": "string",
                    "description": "相关订单号（如有）",
                },
            },
            "required": ["category", "description"],
        },
    ),
    ToolDefinition(
        name="get_recent_orders",
        # Registry key only — deliberately not a dialogue intent, so the
        # slot pipeline can never route here; this tool exists for the
        # agent loop to resolve order context without asking the user.
        intent="recent_orders",
        description=(
            "查询当前用户本人最近的订单列表（订单号、状态、金额、商品、下单时间）。"
            "当用户没有提供订单号时，先调用此工具获取，再从结果中选择订单。"
        ),
        required_slots=[],
        handler=mock_get_recent_orders,
        parameters_schema={
            # No model-supplied parameters: user identity is injected
            # server-side, so cross-customer listing is impossible.
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    ToolDefinition(
        name="get_catalog_stats",
        # Registry key only — deliberately not a dialogue intent, so
        # the slot pipeline can never route here; this tool grounds the
        # agent loop's store-overview answers (same doctrine as
        # recent_orders / knowledge_search).
        intent="catalog_stats",
        description=(
            "查询店铺商品目录概况（类目数量、领域分布、品牌数、商品总数）。"
            "回答「你们卖什么」「有多少类目/多少商品」等店铺概况问题时"
            "必须先调用此工具。"
        ),
        required_slots=[],
        handler=mock_catalog_stats,
        parameters_schema={
            # Whole-store public facts: no per-caller state involved.
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
]
