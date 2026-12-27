"""
Dialogue state definition for LangGraph StateGraph.

Defines the TypedDict state that flows through all graph nodes,
representing the complete dialogue context including intent, slots,
routing decisions, tool results, and intent switch stack.
"""

import time
from typing import Any, TypedDict
from uuid import uuid4

from app.config.settings import settings
from app.models.enums.intent import INTENT_DISPLAY_NAMES

# Cross-day resume (C2): slot keys a customer actually understands. The
# pending list carries schema keys; the recap speaks the customer's words.
_SLOT_DISPLAY: dict[str, str] = {
    "order_id": "订单号",
    "reason": "原因",
    "category": "投诉分类",
    "description": "问题描述",
}


def _cross_day_resume(state: "DialogueState") -> dict[str, Any] | None:
    """Recap an unfinished task when a turn arrives after a long gap.

    Fires only when: the gap since the previous turn crosses the setting,
    and a task is genuinely unfinished — slots still being collected, or a
    suspended frame on the switch stack. A completed or expired-staged
    turn is not "in progress" and gets no recap. Returns ``None`` for the
    common case (same-session continuation, no unfinished task) so the
    field stays out of the way.
    """
    previous = state.get("last_activity_at") or 0.0
    now = time.time()
    if previous <= 0:
        return None  # first turn of the session: nothing to resume
    threshold = settings.CROSS_DAY_GAP_HOURS
    if threshold <= 0:
        return None  # the documented off switch
    gap_hours = (now - previous) / 3600.0
    if gap_hours < threshold:
        return None

    pending_slots = list(state.get("pending_slots") or [])
    stack = [
        item for item in state.get("state_stack") or [] if item.get("queued_from") != "multi_intent"
    ]
    if not pending_slots and not stack:
        return None

    lang = "zh"
    if pending_slots:
        intent_key = state.get("intent", "")
        filled = state.get("filled_slots") or {}
    elif stack:
        frame = stack[-1]
        intent_key = frame.get("intent", "")
        filled = frame.get("filled_slots") or {}
        pending_slots = list(frame.get("pending_slots") or [])
    else:  # pragma: no cover - guarded above
        return None

    display = INTENT_DISPLAY_NAMES.get(intent_key, intent_key)
    filled_text = "、".join(str(value) for value in filled.values()) if filled else "（暂无）"
    pending_text = "、".join(_SLOT_DISPLAY.get(key, key) for key in pending_slots) or "（无）"
    return {
        "display": display,
        "filled": filled_text,
        "pending": pending_text,
        "gap_hours": round(gap_hours, 1),
        "lang": lang,
    }


class ToolExecutionContext(TypedDict):
    """Last tool-bearing turn, retained only for human handoff context."""

    turn_id: str
    tool_result: dict[str, Any]
    executed_tools: list[dict[str, Any]]


class TurnState(TypedDict, total=False):
    """Transient fields replaced at the start of every new graph invocation.

    Tool results, retrieval and output in this state all belong to turn_id.
    They must never be carried into a later turn by the checkpointer.
    """

    turn_id: str
    prev_intent: str
    confidence: float
    slot_prompt: str
    route: str
    route_after_agent: str
    route_after_faq: str
    route_after_cache: str
    tool_name: str
    tool_result: dict[str, Any]
    executed_tools: list[dict[str, Any]]
    # Durable execution record status is independent of business success.
    action_execution: dict[str, Any]
    retrieved_docs: list[dict[str, Any]]
    sources: list[str]
    citations: list[dict[str, Any]]
    # True when a retrieval leg actually ran this turn (empty results
    # included) — begin_turn pre-clears retrieved_docs to [], so the
    # generation-side no-evidence branch cannot key on emptiness alone.
    retrieval_ran: bool
    # True when a retrieval leg raised instead of answering: the
    # evidence gap is a service outage, not missing knowledge, and the
    # user-facing copy must say so (retry/handoff vs rephrase).
    retrieval_degraded: bool
    response: str
    handoff_reason: str
    handoff_declined: bool
    handoff_ticket_id: int
    # Empty when no handoff was attempted; otherwise "queued" or "failed".
    handoff_outcome: str
    blocked: bool
    blocked_reason: str
    # True when this turn's generation folded in session history or
    # cross-session user facts: the answer is personal to this dialogue
    # and must never enter a shared (cross-session) cache — see the
    # L0/L1 write gates in chat_service / nodes.
    personalized: bool
    # Sticky for this turn once context or unavailable history makes a
    # shared answer unsafe. False is not proof of an empty conversation;
    # L0/L1 must still check their history provider before replaying.
    shared_cache_blocked: bool

    # Serial scheduling is turn-local; queued requests themselves are durable.
    request_detection: dict[str, Any]
    multi_intent_turn: bool
    multi_intent_original_message: str
    multi_intent_outputs: list[dict[str, Any]]
    multi_intent_overflow: list[str]
    multi_intent_next: bool
    multi_intent_stop: bool
    # Set on a cancel or a denial that keeps the requests made after it on
    # the same turn: they are served once its reply is out.
    cancel_with_requests: bool
    # Which order instance inside the active request's source span this
    # frame owns (shared-target expansion): slot extraction binds the
    # entity_index-th order reference, not always the first.
    entity_index: int
    # Set when admission turned the turn into a fixed clarification copy;
    # collect_slots must not re-extract and overwrite that prompt.
    # A proposed read grant is consumed by routing after the old task is snapshotted.
    admission_read_grant: dict[str, Any] | None
    admission_clarify: bool


class DialogueState(TurnState, total=False):
    """
    State flowing through the dialogue graph.

    LangGraph merges returned dicts into the state automatically.
    Each node returns only the fields it wants to update. Fields declared
    here survive new turns; inherited TurnState fields are reset first.
    """

    # Input
    message: str
    session_id: int
    user_id: int

    # Intent
    intent: str

    # Slots
    filled_slots: dict[str, Any]
    pending_slots: list[str]

    # Tool execution
    # Historical context is deliberately separate from current results:
    # only the handoff node consumes it, never response generation.
    last_tool_execution: ToolExecutionContext
    # A refund review whose ticket could not be recorded. Keep its
    # structured context until an explicit handoff retry succeeds, even
    # if a later tool call replaces last_tool_execution in the meantime.
    # This is retry context only; it must never execute the refund again.
    pending_refund_review: dict[str, Any] | None
    # Set while an irreversible tool is staged awaiting explicit user
    # confirmation: {"intent": ..., "args": {...}}
    pending_confirmation: dict[str, Any] | None
    # A short-lived proposal to run an order-status READ after a condition
    # clarification. Never stores authority to execute the original write.
    pending_admission_request: dict[str, Any] | None
    # Durable, task-owned authority. A new frame with a missing payload fails closed.
    request_policy: dict[str, Any] | None
    request_policy_required: bool
    # True from the turn a task's tool actually ran (direct execution,
    # confirm-resolved staging, or an agent tool call) until the next
    # intent switch consumes it. An executed task is terminal: it is
    # never pushed onto the switch stack, never auto-resumed, and no
    # longer captures follow-ups — re-entering it risks re-executing an
    # irreversible action (double refund).
    task_executed: bool

    # Intent switch stack (manually managed, not a reducer)
    state_stack: list[dict[str, Any]]
    active_request_id: str
    active_request_query: str

    # Cross-day resume (C2): when a turn arrives after a long gap and a
    # task is unfinished, begin_turn computes a recap that the reply
    # carries ("上次在办理退款，还差：退款原因"). computed fresh per turn;
    # never cached.
    last_activity_at: float
    cross_day_resume: dict[str, Any] | None


def begin_turn(state: DialogueState) -> DialogueState:
    """Reset per-turn outputs before guardrails, caches or routing run.

    Returning only transient updates preserves slots, confirmations,
    task terminality and suspended tasks. Each collection is fresh.
    A resumed checkpoint inside a turn does not traverse this entry node.
    """
    updates: DialogueState = {
        "turn_id": uuid4().hex,
        "prev_intent": "",
        "confidence": 0.0,
        "slot_prompt": "",
        "route": "",
        "route_after_agent": "",
        "route_after_faq": "",
        "route_after_cache": "",
        "tool_name": "",
        "tool_result": {},
        "executed_tools": [],
        "action_execution": {},
        "retrieved_docs": [],
        "sources": [],
        "citations": [],
        "retrieval_ran": False,
        "retrieval_degraded": False,
        "response": "",
        "handoff_reason": "",
        "handoff_declined": False,
        "handoff_ticket_id": 0,
        "handoff_outcome": "",
        "blocked": False,
        "blocked_reason": "",
        "personalized": False,
        "shared_cache_blocked": False,
        "request_detection": {},
        "multi_intent_turn": bool(state.get("active_request_id"))
        or any(
            item.get("queued_from") == "multi_intent" for item in state.get("state_stack") or []
        ),
        "multi_intent_original_message": state.get("message", ""),
        "multi_intent_outputs": [],
        "multi_intent_overflow": [],
        "multi_intent_next": False,
        "multi_intent_stop": False,
        "cancel_with_requests": False,
        "admission_clarify": False,
        "admission_read_grant": None,
        "entity_index": 0,
        "cross_day_resume": _cross_day_resume(state),
        "last_activity_at": time.time(),
    }
    if state.get("tool_result") or state.get("executed_tools"):
        updates["last_tool_execution"] = {
            "turn_id": state.get("turn_id", ""),
            "tool_result": state.get("tool_result") or {},
            "executed_tools": state.get("executed_tools") or [],
        }
    return updates
