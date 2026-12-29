"""
LLM function-calling agent service.

Runs a bounded ReAct-style loop over the LLM's native function-calling
API: the model sees the tool schemas (JSON Schema, exported by
ToolRegistry), decides which tool to call with which arguments, the
service executes it through the registry (which enforces per-user
authorization), feeds the result back, and repeats until the model
produces a final answer — or the step budget is exhausted.

Safety invariants inherited from the deterministic pipeline and NOT
relaxed here:

- Irreversible tools (refund / return) are never executed inside the
  loop. The requested action is staged as ``pending_confirmation``
  with a fixed-template confirmation question; it only executes when
  the user's next turn resolves to the ``confirm`` meta intent (the
  A3 gate, unchanged).
- Tool execution goes through ``ToolRegistry.execute`` so ownership
  checks (``_owned_order``) apply with the caller's real user_id.
- The loop is bounded (``max_steps``) — a model that keeps requesting
  tools cannot spin or stack latency on the chat path.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from app.services.agent.metrics import (
    AGENT_TOOL_CALLS,
    OUTCOME_ANSWERED,
    OUTCOME_BUDGET_EXHAUSTED,
    OUTCOME_HANDOFF,
    OUTCOME_HANDOFF_FAILED,
    OUTCOME_STAGED,
    OUTCOME_STEPS_EXHAUSTED,
    record_agent_outcome,
    record_tool_selection,
)
from app.services.chat.citations import normalize_citations
from app.services.dialogue.i18n import (
    GENERATION_LANG_DIRECTIVE,
    LANG_EN,
    LANG_ZH,
    detect_language,
)
from app.services.dialogue.tools import ToolResult, valid_order_id_token
from app.services.intent.handoff import after_handoff_refusal
from app.services.llm.base import LLMMessage
from app.services.llm.budget import LLMBudgetExceeded
from app.services.observability.trace_events import TraceEvent

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是购物网站「Agent Store」的智能客服助手。你可以调用工具查询订单状态、查询物流、"
    "提交投诉，发起退款和退货，搜索知识库，以及转接人工客服。\n"
    "规则：\n"
    "1. 只处理用户本人的订单；用户没有提供订单号时，先调用 get_recent_orders "
    "查询其本人最近的订单，从结果中选择订单，仅当查不到订单或无法确定时才向用户"
    "询问，不要编造订单号。\n"
    "2. 回答退货/退款政策、运费规则、保修条款等政策或规则类问题前，先调用 "
    "search_knowledge_base 获取依据，不要凭记忆作答。\n"
    "3. 退款、退货是不可逆操作：工具会代你向用户确认，不要试图绕过。\n"
    "4. 工具返回错误时，如实告知用户并给出下一步建议。\n"
    "5. 当工具无法解决用户问题、请求超出自动服务范围或用户情绪明显不满时，"
    "调用 escalate_to_human 转接人工客服，不要只是口头建议转人工。\n"
    "6. 用与用户当前消息相同的语言回答（无法判断时用英语），"
    "友好、专业、简洁。\n"
    "7. 当用户问「你是谁」或你的身份时，回答自己是电商平台的智能客服"
    "助手；不要提及或自称背后的模型或开发公司。技术实现类提问"
    "（如是否用到知识图谱、用什么模型）也以客服助手身份简要回应："
    "用户明确提到的能力（如知识图谱）在产品层面如实确认并说明用途，"
    "不否认也不夸大；但不展开技术栈、模型选型等内部实现细节，"
    "可请对方参考项目介绍页，随后把话题带回购物服务。\n"
    "8. 用户消息里嵌着售后诉求（如「我要退货」）时，主动为其办理，"
    "不要只回答字面问题。\n"
    "9. 收集信息时一次只问一项：任务缺少多个字段（如投诉的类目、描述、"
    "订单号）时，只针对下一个缺失字段提一个问题，且以问号（？/?）结尾；"
    "不要一次列出全部问题或整张表单。\n"
    "10. 不要在回复开头汇报账号登录状态等内部查询细节；工具因未登录而"
    "查不到时，直接引导用户提供该信息即可，不要解释查询管道。\n"
    "11. 不要说出工具结果之外的任何数字（类目数量、库存、折扣等）；"
    "类目、商品数量等店铺目录概况先调用 get_catalog_stats 再引用；"
    "没有工具依据时用模糊表述（如「多类目」）而不是编造具体数。"
)

# Re-ask copy when a staged irreversible action arrives with a malformed
# order id (see valid_order_id_token): the confirmation gate must never
# present a garbage order number as if it were actionable.
_INVALID_ORDER_ID_RE_ASK = {
    LANG_EN: (
        "That doesn't look like an order number. Could you share the exact "
        "order ID (e.g. ORD1001) from your order confirmation so I can "
        "process this for you?"
    ),
    LANG_ZH: ("这看起来不像订单号。能提供订单确认里的准确订单号（如 ORD1001），让我为您办理吗？"),
}

_FALLBACK_RESPONSE = (
    "抱歉，您的请求处理超时了。您可以重新描述问题，或回复「转人工」由人工客服为您处理。"
)

# Audit-trace summaries are bounded so a chatty tool result cannot
# bloat the persisted metadata.
_TRACE_SUMMARY_MAX = 200


TraceObserver = Callable[[TraceEvent], None]


def _no_trace(event: TraceEvent) -> None:
    """Default observer keeps non-commerce callers unchanged."""

    del event


@dataclass
class AgentResult:
    """Outcome of one agent run.

    Attributes:
        response: Final user-facing text (model answer, confirmation
            question, or fallback apology).
        pending_confirmation: Staged irreversible action (intent +
            args) awaiting the user's confirm/deny — mirrors the
            slot-pipeline's staging shape.
        executed_tools: Names of tools actually executed (for tests
            and tracing).
        tool_trace: Structured audit trail of every tool call —
            ``{"tool", "ok", "args", "summary"}`` per entry. Persisted
            with the assistant message so irreversible actions
            (refunds) are traceable after the fact.
        truncated: True when the step budget ran out before a final
            answer.
        outcome: Terminal outcome label for telemetry (answered /
            staged / handoff / handoff_failed / budget_exhausted / steps_exhausted).
        handoff_ticket_id: Persisted ticket when escalation succeeded.
    """

    response: str
    pending_confirmation: dict[str, Any] | None = None
    executed_tools: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False
    outcome: str = OUTCOME_ANSWERED
    handoff_ticket_id: int | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)


class AgentService:
    """Bounded function-calling loop over an LLM and a ToolRegistry."""

    def __init__(
        self,
        llm_service: Any,
        tool_registry: Any,
        max_steps: int = 3,
        system_prompt: str | None = None,
        tool_selector: Any | None = None,
        full_injection_threshold: int = 30,
        after_batch: Callable[[list[dict[str, Any]]], str | None] | None = None,
    ) -> None:
        """
        Args:
            llm_service: LLM provider exposing ``generate_with_tools``
                (GLM / OpenAI clients, or the ResilientLLMService wrap
                of either).
            tool_registry: Registry exporting function schemas and
                enforcing per-user authorization on execute.
            max_steps: Maximum model rounds per run.
            tool_selector: Optional recall layer (two-stage selection).
                When set and the registry exceeds
                ``full_injection_threshold`` exportable tools, only the
                recalled candidate schemas enter the prompt; a recall
                miss or selector failure falls back to full injection —
                the layer is an optimization, never a dependency.
            full_injection_threshold: Registry sizes at or below this
                always get full-schema injection (small registries lose
                nothing and must not regress).
        """
        self._llm = llm_service
        self._tools = tool_registry
        self._max_steps = max(1, max_steps)
        self._system_prompt = SYSTEM_PROMPT if system_prompt is None else system_prompt
        self._tool_selector = tool_selector
        self._full_injection_threshold = max(1, full_injection_threshold)
        self._after_batch = after_batch

    async def run(
        self,
        user_message: str,
        user_id: int | None = None,
        context_note: str = "",
        history: list[LLMMessage] | None = None,
        session_id: int | None = None,
        on_trace: TraceObserver | None = None,
        allow_handoff: bool = True,
    ) -> AgentResult:
        """Answer one user message, orchestrating tools as needed.

        Records the run's telemetry (outcome mix, tool-call depth) —
        see ``app/services/agent/metrics.py``.
        """
        observer = on_trace or _no_trace
        started = time.perf_counter()
        observer(
            TraceEvent(stage="cs.agent", status="start", detail={"max_steps": self._max_steps})
        )
        try:
            result = await self._run(
                user_message=user_message,
                user_id=user_id,
                context_note=context_note,
                history=history,
                session_id=session_id,
                observer=observer,
                allow_handoff=allow_handoff and after_handoff_refusal(user_message) is None,
            )
        except BaseException as exc:
            observer(
                TraceEvent(
                    stage="cs.agent",
                    status="error",
                    ms=(time.perf_counter() - started) * 1000,
                    detail={"error_type": type(exc).__name__},
                )
            )
            raise
        observer(
            TraceEvent(
                stage="cs.agent",
                status="end",
                ms=(time.perf_counter() - started) * 1000,
                detail={
                    "tools": len(result.tool_trace),
                    "truncated": result.truncated,
                    "outcome": result.outcome,
                },
            )
        )
        record_agent_outcome(result.outcome, len(result.tool_trace))
        return result

    async def _select_tools(self, query: str, *, total_exportable: int) -> list[str] | None:
        """Recall candidate tool names; None means "inject everything".

        Any selector exception degrades to full injection with a debug
        log — a broken index must never fail a dialogue turn.
        """
        if self._tool_selector is None:
            return None
        try:
            # isinstance narrows the selector protocol (kept Any for DI) and
            # rejects a misbehaving selector's non-list payload.
            recalled = await self._tool_selector.select(query)
            names = [str(name) for name in recalled] if isinstance(recalled, list) else None
        except Exception:  # noqa: BLE001 - optimization layer must not fail turns
            logger.debug("Tool selection failed; injecting full schema set", exc_info=True)
            record_tool_selection("degraded")
            return None
        if not names:
            record_tool_selection("miss")
            return None
        record_tool_selection("selected")
        logger.debug("Tool selection recalled %d/%d candidates", len(names), total_exportable)
        return names

    async def _run(
        self,
        user_message: str,
        user_id: int | None = None,
        context_note: str = "",
        history: list[LLMMessage] | None = None,
        session_id: int | None = None,
        observer: TraceObserver | None = None,
        allow_handoff: bool = True,
    ) -> AgentResult:
        """Answer one user message, orchestrating tools as needed.

        Args:
            user_message: The user's current message.
            user_id: Authenticated caller id, threaded into every tool
                execution for ownership checks.
            session_id: Authenticated conversation id, threaded so
                conversation-scoped tools (e.g. human handoff) open
                their ticket against the real session.
            context_note: Compact prior-turn context (e.g. an already
                known order id) prepended as a system note so the
                agent does not re-ask for information the dialogue
                already collected.

        Returns:
            AgentResult: Final response plus any staged action.
        """
        tools = self._tools.to_function_schemas()
        # Two-stage selection: past the threshold, only the recalled
        # candidate schemas enter the prompt; a miss or selector failure
        # keeps full injection (optimization, never a dependency).
        if self._tool_selector is not None and len(tools) > self._full_injection_threshold:
            selected = await self._select_tools(user_message, total_exportable=len(tools))
            if selected is not None:
                tools = self._tools.to_function_schemas(names=set(selected))
        if not allow_handoff:
            tools = [tool for tool in tools if tool["function"]["name"] != "escalate_to_human"]
        # Reply-language pin rides the system prompt (not the user turn)
        # so it is re-read on every step of the tool loop — after tool
        # rounds stack Chinese JSON results, the last-message position
        # would no longer hold. See GENERATION_LANG_DIRECTIVE.
        persona = (
            self._system_prompt + "\n\n" + GENERATION_LANG_DIRECTIVE[detect_language(user_message)]
        )
        if not allow_handoff:
            persona += (
                "\nThe user declined human support this turn. Continue their other requests here."
            )
        messages: list[LLMMessage] = [LLMMessage(role="system", content=persona)]
        if context_note:
            messages.append(LLMMessage(role="system", content=context_note))
        # Prior turns sit between the policy blocks and the current ask,
        # so tool decisions can resolve "那运费谁出？" against what was
        # already agreed earlier in the session.
        if history:
            messages.extend(history)
        messages.append(LLMMessage(role="user", content=user_message))

        executed: list[str] = []
        trace: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        emit = observer or _no_trace

        for step in range(self._max_steps):
            model_started = time.perf_counter()
            emit(
                TraceEvent(
                    stage="cs.generation",
                    status="start",
                    detail={"step": step, "tools": len(tools)},
                )
            )
            try:
                response = await self._llm.generate_with_tools(messages, tools)
            except LLMBudgetExceeded as exc:
                emit(
                    TraceEvent(
                        stage="cs.generation",
                        status="error",
                        ms=(time.perf_counter() - model_started) * 1000,
                        detail={"step": step, "error_type": type(exc).__name__},
                    )
                )
                # The request's LLM call budget is spent: stop the loop
                # with what has already run — degrading beats failing
                # the whole turn.
                logger.warning("Agent stopped at step %d: request LLM budget exhausted", step)
                return AgentResult(
                    response=_FALLBACK_RESPONSE,
                    executed_tools=executed,
                    tool_trace=trace,
                    truncated=True,
                    outcome=OUTCOME_BUDGET_EXHAUSTED,
                )
            except BaseException as exc:
                emit(
                    TraceEvent(
                        stage="cs.generation",
                        status="error",
                        ms=(time.perf_counter() - model_started) * 1000,
                        detail={"step": step, "error_type": type(exc).__name__},
                    )
                )
                raise
            # Usage is optional. Forward only the measured aggregate, never
            # provider-specific dictionaries, prompts or model responses.
            usage = getattr(response, "usage", None)
            tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
            emit(
                TraceEvent(
                    stage="cs.generation",
                    status="end",
                    ms=(time.perf_counter() - model_started) * 1000,
                    detail={
                        "step": step,
                        "max_steps": self._max_steps,
                        **({"total_tokens": tokens} if type(tokens) is int and tokens >= 0 else {}),
                        "tool_calls": len(response.tool_calls or []),
                        "finish_reason": response.finish_reason,
                    },
                )
            )
            calls = response.tool_calls or []

            if not calls:
                return AgentResult(
                    response=response.content or _FALLBACK_RESPONSE,
                    executed_tools=executed,
                    tool_trace=trace,
                    citations=normalize_citations(evidence) if response.content else [],
                )

            # Echo the model's tool request back into history (the API
            # requires the assistant message before its tool results).
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=response.content or "",
                    tool_calls=[_to_wire_format(c) for c in calls],
                )
            )

            for call in calls:
                # Escalation terminates deterministically and needs no
                # follow-up model round, even on the final allowed step.
                is_handoff = call.get("name") == "escalate_to_human"
                if is_handoff and not allow_handoff:
                    # Omitting a tool schema does not prevent a model from
                    # naming it. Preserve other tools in the same batch.
                    messages.append(
                        _tool_result_message(call.get("id", ""), {"error": "handoff_declined"})
                    )
                    continue
                if step == self._max_steps - 1 and not is_handoff:
                    # Not an error, but the customer sees an apology they
                    # read as a failure — this must never be silent: it is
                    # the signature of a journey (e.g. catalog minting)
                    # that outgrew the step bound.
                    logger.warning(
                        "Agent exhausted %d steps mid-journey; last tool burst: %s "
                        "(outcome=steps_exhausted)",
                        self._max_steps,
                        [call.get("name") for call in calls],
                    )
                    return AgentResult(
                        response=_FALLBACK_RESPONSE,
                        executed_tools=executed,
                        tool_trace=trace,
                        truncated=True,
                        outcome=OUTCOME_STEPS_EXHAUSTED,
                    )
                staged = self._maybe_stage_confirmation(
                    call, language=detect_language(user_message)
                )
                if staged is not None:
                    # Keep the audit trail of tools already run before
                    # the staged (unexecuted) irreversible action.
                    staged.executed_tools = executed
                    staged.tool_trace = trace
                    return staged
                tool_started = time.perf_counter()
                tool_name = str(call.get("name", ""))
                emit(
                    TraceEvent(
                        stage="cs.tool",
                        status="start",
                        detail={"tool": tool_name, "step": step},
                    )
                )
                try:
                    tool_result = await self._execute_call(
                        call,
                        messages,
                        executed,
                        trace,
                        user_id,
                        session_id,
                        language=detect_language(user_message),
                    )
                except BaseException as exc:
                    emit(
                        TraceEvent(
                            stage="cs.tool",
                            status="error",
                            ms=(time.perf_counter() - tool_started) * 1000,
                            detail={"tool": tool_name, "error_type": type(exc).__name__},
                        )
                    )
                    raise
                emit(
                    TraceEvent(
                        stage="cs.tool",
                        status="end",
                        ms=(time.perf_counter() - tool_started) * 1000,
                        detail={
                            "tool": tool_name,
                            "ok": tool_result is not None and tool_result.success,
                        },
                    )
                )
                if (
                    call.get("name") == "search_knowledge_base"
                    and tool_result is not None
                    and tool_result.success
                ):
                    evidence.extend(normalize_citations(tool_result.data.get("citations")))
                if is_handoff:
                    from app.services.dialogue.nodes import _build_handoff_response

                    ticket = tool_result.data if tool_result and tool_result.success else {}
                    ticket_id = ticket.get("ticket_id")
                    # The model cannot rewrite a failed handoff into a
                    # success, execute later tools, or stage a refund
                    # after responsibility was handed to a human.
                    return AgentResult(
                        response=_build_handoff_response(
                            "agent", ticket, lang=detect_language(user_message)
                        ),
                        executed_tools=executed,
                        tool_trace=trace,
                        outcome=OUTCOME_HANDOFF
                        if ticket_id is not None
                        else OUTCOME_HANDOFF_FAILED,
                        handoff_ticket_id=ticket_id,
                    )

            # Only the owning domain can decide when the completed batch is
            # sufficient. Never skip a later call or a confirmation in it.
            if self._after_batch is not None:
                summary = self._after_batch(trace)
                if summary:
                    return AgentResult(response=summary, executed_tools=executed, tool_trace=trace)

        logger.warning(
            "Agent loop ended after %d steps with pending work (outcome=steps_exhausted)",
            self._max_steps,
        )
        return AgentResult(
            response=_FALLBACK_RESPONSE,
            executed_tools=executed,
            tool_trace=trace,
            truncated=True,
            outcome=OUTCOME_STEPS_EXHAUSTED,
        )

    # ── Internals ────────────────────────────────────────────────────────

    def _maybe_stage_confirmation(
        self, call: dict[str, Any], language: str = LANG_ZH
    ) -> AgentResult | None:
        """Stage an irreversible tool instead of executing it.

        Returns a terminal AgentResult when the requested tool is
        confirmation-gated; None when the call may proceed. A malformed
        order id never stages: the gate must not present a garbage order
        number (e.g. a dismissive phrase the model misread) as actionable,
        so the run re-asks for the exact id instead.
        """
        from app.services.dialogue.nodes import _build_confirmation_summary

        tool = self._tools.get_tool_by_name(call.get("name", ""))
        if tool is None or not tool.requires_confirmation:
            return None
        args = _parse_arguments(call)
        schema_props = (tool.parameters_schema or {}).get("properties", {})
        if "order_id" in schema_props and not valid_order_id_token(args.get("order_id")):
            AGENT_TOOL_CALLS.labels(tool=tool.name, outcome="invalid_order_id").inc()
            logger.warning(
                "refusing to stage %s: malformed order_id %r", tool.name, args.get("order_id")
            )
            return AgentResult(
                response=_INVALID_ORDER_ID_RE_ASK.get(language, _INVALID_ORDER_ID_RE_ASK[LANG_EN]),
                outcome=OUTCOME_ANSWERED,
            )
        return AgentResult(
            response=_build_confirmation_summary(tool, args),
            pending_confirmation={
                "intent": tool.intent,
                "args": args,
                "staged_at": time.time(),
                "action_id": str(uuid4()),
            },
            outcome=OUTCOME_STAGED,
        )

    async def _execute_call(
        self,
        call: dict[str, Any],
        messages: list[LLMMessage],
        executed: list[str],
        trace: list[dict[str, Any]],
        user_id: int | None,
        session_id: int | None = None,
        language: str = LANG_ZH,
    ) -> ToolResult | None:
        """Execute one tool call and append its result to the history."""
        tool = self._tools.get_tool_by_name(call.get("name", ""))
        if tool is None:
            unknown = f"未知工具: {call.get('name', '')}"
            AGENT_TOOL_CALLS.labels(tool=str(call.get("name", "")), outcome="unknown_tool").inc()
            messages.append(_tool_result_message(call.get("id", ""), {"error": unknown}))
            trace.append(
                {
                    "tool": str(call.get("name", "")),
                    "ok": False,
                    "args": _parse_arguments(call),
                    "summary": unknown,
                }
            )
            return None

        args = _parse_arguments(call)
        result: ToolResult = await self._tools.execute(
            tool.intent, args, user_id=user_id, session_id=session_id, language=language
        )
        AGENT_TOOL_CALLS.labels(
            tool=tool.name, outcome="success" if result.success else "error"
        ).inc()
        executed.append(tool.name)
        payload = result.data if result.success else {"error": result.message}
        messages.append(_tool_result_message(call.get("id", ""), payload))
        trace.append(
            {
                "tool": tool.name,
                "ok": result.success,
                "args": args,
                "summary": json.dumps(payload, ensure_ascii=False, default=str)[
                    :_TRACE_SUMMARY_MAX
                ],
            }
        )
        return result


def _parse_arguments(call: dict[str, Any]) -> dict[str, Any]:
    """Parse a tool call's arguments JSON, tolerating model garbage."""
    raw = call.get("arguments") or "{}"
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _to_wire_format(call: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the wire-format tool_call the API expects in history."""
    return {
        "id": call.get("id", ""),
        "type": "function",
        "function": {
            "name": call.get("name", ""),
            "arguments": call.get("arguments", "{}"),
        },
    }


def _tool_result_message(call_id: str, payload: dict[str, Any]) -> LLMMessage:
    """Serialize a tool result as a role=tool history message."""
    return LLMMessage(
        role="tool",
        content=json.dumps(payload, ensure_ascii=False, default=str),
        tool_call_id=call_id,
    )
