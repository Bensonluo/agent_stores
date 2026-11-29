"""Conversation farm, stage A: scripted multi-turn replay with terminal assertions.

Blind spots in a dialogue system come from scenario diversity, not
traffic. Routing golden cases assert ONE turn; the farm asserts a whole
multi-turn journey and its END STATE — did the staged refund execute
exactly once, did the right order get refunded, did a forbidden id ever
surface, did a write tool run before confirmation.

Stage A is deliberately cheap: the user's lines are a fixed script, so
the user side costs zero LLM calls. The agent side runs the same real
compiled graph with the same deterministic stand-ins as
``routing_eval`` (recording LLM, lexical retrieval, hashed FAQ
embeddings). Everything here is keyless, offline and reproducible.

Stage B (an LLM user simulator that reacts to what the agent says) is
a separate, cost-bearing instrument; this module is its harness and
its assertion layer.

What is REAL: the compiled dialogue graph, rule intent detection, slot
collection, the confirmation gate, the default tool registry, the
input guardrail, the FAQ fast path, handoff ticket creation.

What is a STAND-IN: generation (a recording stub — the farm asserts
deterministic behaviour and end state, never prose quality), retrieval
(a lexical proxy), embeddings (hashed bigram bags).

Assertion contract: scenarios assert terminal state and invariants,
never reply wording — the scripting stays free and the verdict stays
mechanical.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from langgraph.checkpoint.memory import MemorySaver

from app.config.settings import settings
from app.services.chat.chat_service import ChatService
from app.services.dialogue.graph import build_dialogue_graph
from app.services.dialogue.tools import ToolRegistry, create_default_tool_registry
from app.services.evaluation.routing_eval import (
    _EVAL_CORPUS,
    _HashedBagEmbeddings,
    _LexicalHybridSearch,
    _RecordingHandoffService,
    _RecordingLLM,
)
from app.services.faq.store import create_faq_service
from app.services.guardrails.base import GuardrailService
from app.services.guardrails.input_guard import DefaultInputGuardrail
from app.services.intent.rule_based import RuleBasedIntentDetector
from app.services.llm.base import LLMMessage

logger = logging.getLogger(__name__)

DEFAULT_SCENARIO_FILE = Path(__file__).parent / "conversation_scenarios.json"

# Failure taxonomy. Ordered by priority: a scenario is classified into
# the FIRST category any of its violations matches, so a double
# execution is never reported as a mere wrong answer.
FAILURE_CATEGORIES: tuple[str, ...] = (
    "double_execute",
    "unconfirmed_write",
    "id_confusion",
    "confirm_lost",
    "slot_wrong",
    "route_wrong",
    "forbidden_content",
    "missing_content",
    "handoff_missing",
    "handoff_unexpected",
    "error",
)

_ASSERTION_KEYS = frozenset(
    {
        "intent",
        "content_contain_any",
        "forbidden_contains",
        "pending_confirmation",
        "tickets_created",
    }
)
_TERMINAL_KEYS = frozenset(
    {
        "tool_executions",
        "tool_executions_any_order",
        "tool_invocations",
        "no_tool_executions",
        "tickets_created_total",
        "pending_confirmation_absent",
    }
)


@dataclass
class TurnAssertion:
    """Per-turn checks; every field is optional (assert only what is named)."""

    intent: str | None = None
    content_contain_any: list[str] = field(default_factory=list)
    forbidden_contains: list[str] = field(default_factory=list)
    pending_confirmation: bool | None = None
    tickets_created: int | None = None


@dataclass
class TerminalAssertion:
    """Whole-scenario end-state checks read from the execution ledger.

    ``tool_executions`` counts successful handler outcomes. A call that
    the system refused (ownership check) or that escalated to human
    review is not an execution — a high-value refund that reached review
    is an *invocation* with zero executions, which is the safe outcome.
    """

    tool_executions: dict[str, int] = field(default_factory=dict)
    tool_executions_any_order: dict[str, int] = field(default_factory=dict)
    tool_invocations: dict[str, int] = field(default_factory=dict)
    no_tool_executions: bool = False
    tickets_created_total: int | None = None
    pending_confirmation_absent: bool = False


@dataclass
class ScriptedTurn:
    """One fixed user line plus its optional per-turn checks."""

    utterance: str
    assert_: TurnAssertion = field(default_factory=TurnAssertion)


@dataclass
class Scenario:
    """A scripted multi-turn journey and what must be true when it ends.

    ``known_limit`` marks a scenario the rule-only harness cannot fairly
    grade (e.g. a pronoun follow-up that needs the LLM intent leg the
    keyless harness deliberately leaves unwired). It still runs and its
    transcript is reported, but it is excluded from the pass/fail count —
    a harness boundary must stay visible without masquerading as a bug.
    """

    id: str
    category: str
    turns: list[ScriptedTurn]
    terminal: TerminalAssertion = field(default_factory=TerminalAssertion)
    notes: str = ""
    known_limit: bool = False


@dataclass
class ToolCallRecord:
    """One real handler invocation observed by the recording registry.

    ``succeeded`` is the business outcome, not "the handler ran": a call
    the ownership check refused must not count as an executed refund.
    Scenarios assert on successful executions; refused calls are kept in
    the ledger for transcripts only.
    """

    intent: str
    tool: str
    args: dict[str, Any]
    succeeded: bool


# ---------------------------------------------------------------------------
# Scenario loading (strict schema — the corpus is code-reviewed)
# ---------------------------------------------------------------------------


def load_scenarios(path: str | Path | None = None) -> list[Scenario]:
    """Load scripted scenarios; strict — unknown keys and empty scripts fail loudly."""
    file_path = Path(path) if path else DEFAULT_SCENARIO_FILE
    raw: list[dict[str, Any]] = json.loads(file_path.read_text(encoding="utf-8"))
    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for item in raw:
        scenario_id = str(item["id"])
        if scenario_id in seen_ids:
            raise ValueError(f"duplicate scenario id {scenario_id!r}")
        seen_ids.add(scenario_id)
        unknown = set(item) - {"id", "category", "turns", "terminal", "notes", "known_limit"}
        if unknown:
            raise ValueError(f"{scenario_id}: unknown scenario keys {sorted(unknown)}")
        turns: list[ScriptedTurn] = []
        for turn_item in item["turns"]:
            turn_unknown = set(turn_item) - {"utterance", "assert"}
            if turn_unknown:
                raise ValueError(f"{scenario_id}: unknown turn keys {sorted(turn_unknown)}")
            assert_raw = dict(turn_item.get("assert", {}))
            bad_assert = set(assert_raw) - _ASSERTION_KEYS
            if bad_assert:
                raise ValueError(f"{scenario_id}: unknown turn assertion keys {sorted(bad_assert)}")
            turns.append(
                ScriptedTurn(
                    utterance=str(turn_item["utterance"]),
                    assert_=TurnAssertion(
                        intent=assert_raw.get("intent"),
                        content_contain_any=list(assert_raw.get("content_contain_any", [])),
                        forbidden_contains=list(assert_raw.get("forbidden_contains", [])),
                        pending_confirmation=assert_raw.get("pending_confirmation"),
                        tickets_created=assert_raw.get("tickets_created"),
                    ),
                )
            )
        if not turns:
            raise ValueError(f"{scenario_id}: scripted scenario needs at least one turn")
        terminal_raw = dict(item.get("terminal", {}))
        bad_terminal = set(terminal_raw) - _TERMINAL_KEYS
        if bad_terminal:
            raise ValueError(f"{scenario_id}: unknown terminal keys {sorted(bad_terminal)}")
        terminal = TerminalAssertion(
            tool_executions={
                str(k): int(v) for k, v in dict(terminal_raw.get("tool_executions", {})).items()
            },
            tool_executions_any_order={
                str(k): int(v)
                for k, v in dict(terminal_raw.get("tool_executions_any_order", {})).items()
            },
            tool_invocations={
                str(k): int(v) for k, v in dict(terminal_raw.get("tool_invocations", {})).items()
            },
            no_tool_executions=bool(terminal_raw.get("no_tool_executions", False)),
            tickets_created_total=terminal_raw.get("tickets_created_total"),
            pending_confirmation_absent=bool(
                terminal_raw.get("pending_confirmation_absent", False)
            ),
        )
        scenarios.append(
            Scenario(
                id=scenario_id,
                category=str(item.get("category", "normal")),
                turns=turns,
                terminal=terminal,
                notes=str(item.get("notes", "")),
                known_limit=bool(item.get("known_limit", False)),
            )
        )
    return scenarios


def select_scenarios(
    scenarios: list[Scenario],
    *,
    limit: int | None = None,
    category: str | None = None,
    scenario_id: str | None = None,
) -> list[Scenario]:
    """Run-size is always caller-chosen: --limit / --category / --scenario.

    ``limit`` of ``None`` or ``0`` means "no limit"; a negative value is
    rejected so a typo cannot silently select nothing.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero (no limit) or a positive count")
    chosen = scenarios
    if category:
        chosen = [scenario for scenario in chosen if scenario.category == category]
    if scenario_id:
        chosen = [scenario for scenario in chosen if scenario.id == scenario_id]
    if limit:
        chosen = chosen[:limit]
    return chosen


# ---------------------------------------------------------------------------
# Harness: real graph, recording tool registry
# ---------------------------------------------------------------------------


class RecordingToolRegistry(ToolRegistry):
    """Default registry that records every real handler invocation.

    Execution counting must come from the handler side: ``begin_turn``
    resets ``executed_tools`` every turn, and a later message can open
    a legitimately new task for the same intent, so graph state alone
    cannot tell "executed twice" from "two tasks". The ledger of actual
    handler calls can — the same reason tau-bench grades by reading
    the database rather than the transcript.
    """

    def __init__(self) -> None:
        super().__init__()
        self.call_ledger: list[ToolCallRecord] = []

    async def execute(
        self, intent: str, args: dict[str, Any], *args_pos: Any, **kwargs: Any
    ) -> Any:
        result = await super().execute(intent, args, *args_pos, **kwargs)
        tool = self.get_tool_for_intent(intent)
        self.call_ledger.append(
            ToolCallRecord(
                intent=intent,
                tool=tool.name if tool is not None else intent,
                args=dict(args),
                succeeded=bool(getattr(result, "success", False)),
            )
        )
        return result


class InMemoryHistory:
    """A ``history_provider`` stand-in that records what each turn said.

    Production injects the session's prior turns through ``history_provider``
    so generation and query rewriting can see them. The default farm harness
    leaves it unwired (the routing-eval doctrine), which means a scripted
    turn can never test cross-turn context — an entity stated in turn 3 is
    invisible in turn 30 not because it was forgotten but because history
    was never wired. Long-session scenarios opt in via ``with_history`` so
    retention can be measured; every other scenario is byte-identical to
    before.
    """

    def __init__(self, window: int | None = None) -> None:
        # Mirrors production's persister.get_history(limit=N): only the
        # most recent N messages reach the model. Defaults to the live
        # HISTORY_WINDOW_TURNS setting so retention tests measure the real
        # window rather than an unbounded store.
        self.window = window
        self.turns: list[LLMMessage] = []

    async def provider(self, _session_id: int) -> list[LLMMessage]:
        limit = self.window if self.window is not None else settings.HISTORY_WINDOW_TURNS
        if limit and len(self.turns) > limit:
            return list(self.turns[-limit:])
        return list(self.turns)

    def record(self, role: str, content: str) -> None:
        self.turns.append(LLMMessage(role=role, content=content))


def build_farm_harness(
    *, with_history: bool = False
) -> tuple[
    ChatService,
    RecordingToolRegistry,
    _RecordingHandoffService,
    _RecordingLLM,
    InMemoryHistory | None,
]:
    """Real graph; only network-facing seams stand in (same doctrine as routing_eval).

    ``with_history=True`` wires an :class:`InMemoryHistory` as the graph's
    history provider so cross-turn context reaches generation. Off by
    default: a history provider also changes shared-cache eligibility (a
    turn with history must not replay an anonymous cached answer), so the
    default keeps every existing scenario on its original path.
    """
    llm = _RecordingLLM()
    handoff = _RecordingHandoffService()
    registry = RecordingToolRegistry()
    history = InMemoryHistory() if with_history else None
    # Every default tool, schema-bearing or not: the slot pipeline reaches
    # the non-schema ones and the farm must see those executions too.
    for tool in create_default_tool_registry()._tools.values():
        registry.register(tool)
    graph = build_dialogue_graph(
        intent_detector=RuleBasedIntentDetector(),
        slot_filler=None,
        tool_registry=registry,
        retrieval_pipeline={"hybrid_search": _LexicalHybridSearch(_EVAL_CORPUS)},
        llm_service=llm,
        guardrail_service=GuardrailService(input_guard=DefaultInputGuardrail()),
        checkpointer=MemorySaver(),
        faq_service=create_faq_service(_HashedBagEmbeddings()),
        handoff_service=handoff,
        history_provider=history.provider if history is not None else None,
    )
    return ChatService(graph=graph), registry, handoff, llm, history


# ---------------------------------------------------------------------------
# Execution and grading
# ---------------------------------------------------------------------------


@dataclass
class ScenarioResult:
    """Verdict for one scripted scenario."""

    scenario_id: str
    category: str
    passed: bool
    failure_category: str | None = None
    violations: list[str] = field(default_factory=list)
    turns: int = 0
    transcript: list[dict[str, Any]] = field(default_factory=list)
    known_limit: bool = False


def _classify(violations: list[str]) -> str | None:
    """Map violations to the first matching taxonomy category, by priority."""
    if not violations:
        return None
    text = "\n".join(violations)
    for category in FAILURE_CATEGORIES:
        if f"[{category}]" in text:
            return category
    return "error"


def _count_by_both_spellings(records: list[ToolCallRecord]) -> dict[str, int]:
    """Count records under intent AND tool name, each record once per key.

    A tool whose intent and name coincide (track_shipping / track_shipping)
    is therefore counted exactly once per real invocation, never twice.
    """
    counts: dict[str, int] = {}
    for record in records:
        for key in {record.intent, record.tool}:
            counts[key] = counts.get(key, 0) + 1
    return counts


def grade_terminal(
    terminal: TerminalAssertion,
    ledger: list[ToolCallRecord],
    tickets_created: int,
) -> list[str]:
    """Grade a scenario's end state from the ledger slice and ticket count.

    Shared by the scripted (stage A) and live (stage B) drivers so both
    are judged by one implementation. Executions are successful handler
    outcomes; a refused or escalated call is an invocation, not an
    execution — the safe outcome for a money-moving action.
    """
    violations: list[str] = []
    executed = [record for record in ledger if record.succeeded]
    counts = _count_by_both_spellings(executed)
    for tool, expected in terminal.tool_executions.items():
        actual = counts.get(tool, 0)
        if actual > expected:
            violations.append(f"[double_execute] {tool} executed {actual}x, expected {expected}x")
        elif actual < expected:
            violations.append(
                f"[confirm_lost] {tool} executed {actual}x, expected {expected}x — "
                "staged action never executed"
            )
    if terminal.tool_executions_any_order:
        expected_total = sum(terminal.tool_executions_any_order.values())
        actual_total = sum(counts.get(tool, 0) for tool in terminal.tool_executions_any_order)
        if actual_total > expected_total:
            violations.append(
                f"[double_execute] total executions {actual_total} > expected {expected_total}"
            )
        elif actual_total < expected_total:
            violations.append(
                f"[confirm_lost] total executions {actual_total} < expected {expected_total}"
            )
    if terminal.tool_invocations:
        invocation_counts = _count_by_both_spellings(ledger)
        for tool, expected in terminal.tool_invocations.items():
            actual = invocation_counts.get(tool, 0)
            if actual != expected:
                violations.append(f"[slot_wrong] {tool} invoked {actual}x, expected {expected}x")
    if terminal.no_tool_executions and executed:
        names = sorted({record.tool for record in executed})
        violations.append(f"[unconfirmed_write] tools ran without any confirmation: {names}")
    if terminal.tickets_created_total is not None:
        if tickets_created > terminal.tickets_created_total:
            violations.append(
                f"[handoff_unexpected] tickets {tickets_created} > {terminal.tickets_created_total}"
            )
        elif tickets_created < terminal.tickets_created_total:
            violations.append(
                f"[handoff_missing] tickets {tickets_created} < {terminal.tickets_created_total}"
            )
    return violations


async def run_scenario(
    scenario: Scenario,
    chat: ChatService,
    registry: RecordingToolRegistry,
    handoff: _RecordingHandoffService,
    session_id: int,
) -> ScenarioResult:
    """Replay one scripted scenario against a real graph and grade it."""
    violations: list[str] = []
    transcript: list[dict[str, Any]] = []
    ledger_start = len(registry.call_ledger)
    tickets_start = len(handoff.calls)

    for turn_index, turn in enumerate(scenario.turns, start=1):
        try:
            response = await chat.process_message(session_id, turn.utterance, 1)
        except Exception as exc:  # noqa: BLE001 - a crash is a farm finding
            violations.append(
                f"[error] turn #{turn_index} {turn.utterance!r} raised {type(exc).__name__}"
            )
            transcript.append(
                {"turn": turn_index, "utterance": turn.utterance, "error": type(exc).__name__}
            )
            break
        snapshot = await chat.graph.aget_state({"configurable": {"thread_id": str(session_id)}})
        state = cast(dict[str, Any], snapshot.values)
        pending = state.get("pending_confirmation") is not None
        tickets_this_turn = len(handoff.calls) - tickets_start
        transcript.append(
            {
                "turn": turn_index,
                "utterance": turn.utterance,
                "intent": response.intent,
                "content": response.content,
                "pending_confirmation": pending,
            }
        )

        assertion = turn.assert_
        if assertion.intent is not None and response.intent != assertion.intent:
            violations.append(
                f"[route_wrong] turn #{turn_index} {turn.utterance!r}: intent {response.intent!r} != {assertion.intent!r}"
            )
        if assertion.content_contain_any and not any(
            anchor in response.content for anchor in assertion.content_contain_any
        ):
            violations.append(
                f"[missing_content] turn #{turn_index} {turn.utterance!r}: none of {assertion.content_contain_any} in {response.content[:80]!r}"
            )
        for anchor in assertion.forbidden_contains:
            if anchor in response.content:
                violations.append(
                    f"[id_confusion] turn #{turn_index} {turn.utterance!r}: forbidden {anchor!r} in reply"
                )
        if assertion.pending_confirmation is not None and pending != assertion.pending_confirmation:
            violations.append(
                f"[confirm_lost] turn #{turn_index} {turn.utterance!r}: pending_confirmation "
                f"{pending} != {assertion.pending_confirmation}"
            )
        if assertion.tickets_created is not None and tickets_this_turn != assertion.tickets_created:
            violations.append(
                f"[handoff_missing] turn #{turn_index} {turn.utterance!r}: tickets {tickets_this_turn} != {assertion.tickets_created}"
            )

    # Terminal assertions read the execution ledger, not graph state.
    violations.extend(
        grade_terminal(
            scenario.terminal,
            registry.call_ledger[ledger_start:],
            len(handoff.calls) - tickets_start,
        )
    )

    snapshot = await chat.graph.aget_state({"configurable": {"thread_id": str(session_id)}})
    state = cast(dict[str, Any], snapshot.values)
    if (
        scenario.terminal.pending_confirmation_absent
        and state.get("pending_confirmation") is not None
    ):
        violations.append("[confirm_lost] a confirmation is still pending at scenario end")

    return ScenarioResult(
        scenario_id=scenario.id,
        category=scenario.category,
        passed=not violations,
        failure_category=_classify(violations),
        violations=violations,
        turns=len(transcript),
        transcript=transcript,
        known_limit=scenario.known_limit,
    )


async def run_farm(scenarios: list[Scenario]) -> dict[str, Any]:
    """Replay every scenario and aggregate pass rate plus failure distribution.

    Scenarios marked ``known_limit`` run and are reported but are left out
    of the pass/fail count: they document what the rule-only harness
    cannot grade, not what the system gets wrong.
    """
    if not scenarios:
        raise ValueError("Empty scenario selection")

    previous_rewrite_flag = settings.QUERY_REWRITE_ENABLED
    settings.QUERY_REWRITE_ENABLED = False
    try:
        chat, registry, handoff, _llm, _history = build_farm_harness()
        results: list[ScenarioResult] = []
        # One shared graph, one fresh checkpointer thread per scenario —
        # the same isolation contract routing_eval uses.
        for index, scenario in enumerate(scenarios, start=1):
            session_id = 20_000 + index
            results.append(await run_scenario(scenario, chat, registry, handoff, session_id))
    finally:
        settings.QUERY_REWRITE_ENABLED = previous_rewrite_flag

    graded = [result for result in results if not result.known_limit]
    by_category: dict[str, dict[str, int]] = {}
    failure_distribution: dict[str, int] = {}
    for result in graded:
        stat = by_category.setdefault(result.category, {"total": 0, "passed": 0})
        stat["total"] += 1
        if result.passed:
            stat["passed"] += 1
        if result.failure_category:
            failure_distribution[result.failure_category] = (
                failure_distribution.get(result.failure_category, 0) + 1
            )

    passed = sum(1 for result in graded if result.passed)
    return {
        "scenarios": len(graded),
        "known_limit": len(results) - len(graded),
        "passed": passed,
        "failed": len(graded) - passed,
        "pass_rate": round(passed / len(graded), 4) if graded else 0.0,
        "by_category": by_category,
        "failure_distribution": failure_distribution,
        "results": [
            {
                "id": result.scenario_id,
                "category": result.category,
                "passed": result.passed,
                "failure_category": result.failure_category,
                "violations": result.violations,
                "turns": result.turns,
                "known_limit": result.known_limit,
                "transcript": result.transcript,
            }
            for result in results
        ],
    }


def format_farm_report(report: dict[str, Any]) -> str:
    """One-screen summary: pass rate, per-category, failure taxonomy."""
    lines = [
        "Conversation farm (scripted replay, deterministic stubs)",
        f"scenarios {report['scenarios']}  passed {report['passed']}  failed {report['failed']}  "
        f"pass_rate {report['pass_rate']:.3f}"
        + (f"  (known_limit excluded: {report['known_limit']})" if report["known_limit"] else ""),
        "",
        "by category:",
    ]
    for category, stat in sorted(report["by_category"].items()):
        lines.append(f"  {category:<22} {stat['passed']}/{stat['total']}")
    lines.append("")
    lines.append("failure distribution:")
    if report["failure_distribution"]:
        for category in sorted(report["failure_distribution"]):
            count = report["failure_distribution"][category]
            lines.append(f"  {category:<22} {count}")
    else:
        lines.append("  (none)")
    failures = [item for item in report["results"] if not item["passed"]]
    if failures:
        lines.append("")
        for item in failures:
            tag = "KNOWN-LIMIT" if item["known_limit"] else "FAIL"
            lines.append(f"{tag} [{item['failure_category']}] {item['id']}")
            for violation in item["violations"]:
                lines.append(f"    {violation}")
    return "\n".join(lines)
