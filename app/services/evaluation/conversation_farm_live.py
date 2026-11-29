"""Conversation farm, stage B: a live LLM user simulator over the stage-A harness.

Stage A replays fixed scripts: cheap and deterministic, but the user
side cannot react to what the agent actually said. Stage B replaces the
scripted user lines with an LLM playing the customer, driven by a persona
and a goal, so the agent meets a live opponent — the user who refuses to
give the order number, gives a wrong one first, changes the subject, or
agrees in an unexpected phrasing.

This is the cost-bearing instrument, by design:

- BOTH sides call a real model here. The agent under test must also be
  live, otherwise a live user is talking to a scripted stub and the
  conversation collapses into nonsense that tells you nothing.
- Therefore every run is bounded by the caller: ``--limit N`` scenarios,
  a per-scenario turn cap, and a token budget that stops the run early.
  Token usage is read from each response's ``usage`` and reported, so
  the real cost is measured, never guessed.
- Unit tests never touch a model: the simulator and the agent LLM are
  both injected, and tests pass recording stubs.

What is reused from stage A unchanged: the recording tool registry, the
terminal assertions, the failure taxonomy, ``known_limit``. A scenario
written for stage A runs here as-is — the scripted ``turns`` are ignored
in favour of the goal, and the terminal assertions still apply. The
grading is the same function, not a copy of it.

The simulator never sees the assertions. It is given the persona, the
goal and the transcript only, so it cannot "answer the test".
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from app.services.chat.chat_service import ChatService
from app.services.evaluation.conversation_farm import (
    RecordingToolRegistry,
    Scenario,
    ScenarioResult,
    grade_terminal,
)
from app.services.evaluation.routing_eval import _RecordingHandoffService
from app.services.llm.base import LLMMessage, LLMResponse, LLMServiceBase

logger = logging.getLogger(__name__)

# A simulated user speaks like a customer, not like a test author.
_USER_SYSTEM_PROMPT = (
    "你是在网店购物的顾客，正在和店铺的智能客服对话。"
    "根据你的人设和目标，用一两句自然、口语化的话回复客服；"
    "可以不配合、省略、改口、跑题，像真实顾客一样。"
    "只输出你这一轮要说的话，不要旁白、不要解释、不要引号。"
)

# When the user's goal is satisfied (or clearly unreachable) they wrap up.
_GOAL_DONE_MARKER = "【结束】"

# Hard ceilings so one runaway conversation cannot burn the budget.
_MAX_USER_REPLY_CHARS = 200


@dataclass
class TokenUsage:
    """Cumulative token spend of one run, split by side."""

    user_simulator: int = 0
    agent: int = 0
    calls_user: int = 0
    calls_agent: int = 0

    @property
    def total(self) -> int:
        return self.user_simulator + self.agent

    def add_user(self, usage: dict[str, Any] | None) -> None:
        self.user_simulator += int((usage or {}).get("total_tokens", 0) or 0)
        self.calls_user += 1

    def add_agent(self, tokens: int) -> None:
        self.agent += max(0, tokens)
        self.calls_agent += 1

    def as_dict(self) -> dict[str, int]:
        return {
            "user_simulator_tokens": self.user_simulator,
            "agent_tokens": self.agent,
            "total_tokens": self.total,
            "user_simulator_calls": self.calls_user,
            "agent_calls": self.calls_agent,
        }


@dataclass
class LiveScenarioResult(ScenarioResult):
    """Stage-A result plus the live transcript's cost."""

    usage: dict[str, int] = field(default_factory=dict)
    stopped_early: str | None = None


class LiveUserSimulator:
    """An LLM playing the customer, driven by persona + goal + transcript."""

    def __init__(
        self,
        llm: LLMServiceBase,
        *,
        max_tokens: int = 120,
        temperature: float = 0.7,
    ) -> None:
        self._llm = llm
        self._max_tokens = max_tokens
        self._temperature = temperature

    async def next_turn(
        self,
        persona: str,
        goal: str,
        transcript: list[dict[str, Any]],
        usage: TokenUsage,
    ) -> tuple[str, bool]:
        """Return ``(user_line, done)``.

        ``done`` is True when the simulator signalled the goal is settled
        (satisfied or abandoned). An unusable reply after one retry comes
        back as ``("", True)`` — it must never reach the agent as-is.
        """
        messages = [
            LLMMessage(role="system", content=_USER_SYSTEM_PROMPT),
            LLMMessage(role="system", content=f"你的人设：{persona}\n你的目标：{goal}"),
        ]
        if not transcript:
            # Opening line: the simulator states the goal in its own words.
            messages.append(LLMMessage(role="user", content="请说出你的第一句话。"))
        else:
            for entry in transcript:
                messages.append(LLMMessage(role="user", content=str(entry["user"])))
                messages.append(LLMMessage(role="assistant", content=str(entry["agent"])))
            messages.append(
                LLMMessage(
                    role="user",
                    content=(
                        "这是到目前为止的对话（你说的和客服说的交替）。"
                        "请说出你作为顾客的下一句话。"
                        f"如果目标已经达成或者你决定放弃，在开头加上{_GOAL_DONE_MARKER}。"
                    ),
                )
            )

        for attempt in range(2):
            response = await self._llm.generate(
                messages, max_tokens=self._max_tokens, temperature=self._temperature
            )
            usage.add_user(response.usage)
            line, done = self._extract(response.content)
            if line:
                return line, done
            if attempt == 0:
                messages.append(
                    LLMMessage(role="user", content="上一条回复为空。请只输出顾客说的话。")
                )
        return "", True

    @staticmethod
    def _extract(content: str) -> tuple[str, bool]:
        """Pull the customer line out of the model output; empty when unusable."""
        text = (content or "").strip()
        done = _GOAL_DONE_MARKER in text
        text = text.replace(_GOAL_DONE_MARKER, "").strip()
        # A narration prefix ("顾客：...") is not something a customer says.
        # Strip it BEFORE the quote check: the prefix hides the opening quote.
        for prefix in ("顾客：", "顾客:", "我：", "我:"):
            if text.startswith(prefix):
                text = text[len(prefix) :].strip()
        if len(text) >= 2 and text[0] in '“"「' and text[-1] in '”"」':
            text = text[1:-1].strip()
        text = text.splitlines()[0].strip() if text else ""
        if not text or len(text) > _MAX_USER_REPLY_CHARS:
            return "", done
        return text, done


class AccountingLLM(LLMServiceBase):
    """Wraps the agent's LLM so every call's token usage is accounted.

    Non-streaming calls read the provider's ``usage`` payload. Streaming
    carries none, so tokens are estimated from characters — the
    conservative direction for CJK, which this budget wants.
    """

    def __init__(self, inner: LLMServiceBase, usage: TokenUsage) -> None:
        super().__init__(api_key=getattr(inner, "api_key", "farm"), model=inner.model)
        self._inner = inner
        self._usage = usage

    async def generate(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        response = await self._inner.generate(messages, max_tokens, temperature, **kwargs)
        self._usage.add_agent(int((response.usage or {}).get("total_tokens", 0) or 0))
        return response

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        prompt_chars = sum(len(str(message.content)) for message in messages)
        emitted = 0
        async for chunk in self._inner.generate_stream(messages, max_tokens, temperature, **kwargs):
            emitted += len(chunk)
            yield chunk
        self._usage.add_agent(prompt_chars + emitted)

    def estimate_tokens(self, text: str) -> int:
        return self._inner.estimate_tokens(text)

    async def count_tokens(self, messages: list[LLMMessage]) -> int:
        return await self._inner.count_tokens(messages)


def build_live_harness(
    agent_llm: LLMServiceBase,
    usage: TokenUsage,
) -> tuple[ChatService, RecordingToolRegistry, _RecordingHandoffService]:
    """Stage-A harness with a live agent LLM swapped in for the recording stub.

    The graph, registry, guardrail, FAQ and handoff seams are identical to
    stage A; only generation becomes real. Retrieval stays the lexical
    proxy — retrieval quality is the retrieval baseline's job.
    """
    from langgraph.checkpoint.memory import MemorySaver

    from app.services.dialogue.graph import build_dialogue_graph
    from app.services.dialogue.tools import create_default_tool_registry
    from app.services.evaluation.routing_eval import (
        _EVAL_CORPUS,
        _HashedBagEmbeddings,
        _LexicalHybridSearch,
        _RecordingHandoffService,
    )
    from app.services.faq.store import create_faq_service
    from app.services.guardrails.base import GuardrailService
    from app.services.guardrails.input_guard import DefaultInputGuardrail
    from app.services.intent.rule_based import RuleBasedIntentDetector

    handoff = _RecordingHandoffService()
    registry = RecordingToolRegistry()
    for tool in create_default_tool_registry()._tools.values():
        registry.register(tool)
    graph = build_dialogue_graph(
        intent_detector=RuleBasedIntentDetector(),
        slot_filler=None,
        tool_registry=registry,
        retrieval_pipeline={"hybrid_search": _LexicalHybridSearch(_EVAL_CORPUS)},
        llm_service=AccountingLLM(agent_llm, usage),
        guardrail_service=GuardrailService(input_guard=DefaultInputGuardrail()),
        checkpointer=MemorySaver(),
        faq_service=create_faq_service(_HashedBagEmbeddings()),
        handoff_service=handoff,
    )
    return ChatService(graph=graph), registry, handoff


async def run_live_scenario(
    scenario: Scenario,
    simulator: LiveUserSimulator,
    chat: ChatService,
    registry: RecordingToolRegistry,
    handoff: _RecordingHandoffService,
    session_id: int,
    usage: TokenUsage,
    *,
    persona: str,
    goal: str,
    max_turns: int,
    token_budget: int,
) -> LiveScenarioResult:
    """Drive one scenario with a live user; grade it with the stage-A grader."""
    transcript: list[dict[str, Any]] = []
    stopped_early: str | None = None
    ledger_start = len(registry.call_ledger)
    tickets_start = len(handoff.calls)

    for _turn in range(max_turns):
        if usage.total >= token_budget:
            stopped_early = "token_budget"
            break
        user_line, done = await simulator.next_turn(persona, goal, transcript, usage)
        if not user_line:
            stopped_early = None if done else "simulator_unusable"
            break
        try:
            response = await chat.process_message(session_id, user_line, 1)
        except Exception as exc:  # noqa: BLE001 - a crash is a farm finding
            transcript.append({"user": user_line, "agent": "", "error": type(exc).__name__})
            stopped_early = "agent_error"
            break
        transcript.append({"user": user_line, "agent": response.content})
        if done:
            break
    else:
        stopped_early = "max_turns"

    if stopped_early is None and usage.total >= token_budget:
        stopped_early = "token_budget"

    # Same grader as stage A: it reads the ledger slice and handoff
    # counter, so live and scripted scenarios are judged identically.
    violations = grade_terminal(
        scenario.terminal,
        registry.call_ledger[ledger_start:],
        len(handoff.calls) - tickets_start,
    )
    return LiveScenarioResult(
        scenario_id=scenario.id,
        category=scenario.category,
        passed=not violations,
        failure_category=_classify(violations),
        violations=violations,
        turns=len(transcript),
        transcript=transcript,
        known_limit=scenario.known_limit,
        usage=usage.as_dict(),
        stopped_early=stopped_early,
    )


def _classify(violations: list[str]) -> str | None:
    """Map violations to the first matching taxonomy category, by priority."""
    from app.services.evaluation.conversation_farm import _classify as stage_a_classify

    return stage_a_classify(violations)


async def run_live_farm(
    scenarios: list[Scenario],
    simulator: LiveUserSimulator,
    agent_llm: LLMServiceBase,
    *,
    max_turns: int = 8,
    token_budget_per_scenario: int = 20_000,
    total_token_budget: int | None = None,
) -> dict[str, Any]:
    """Run every scenario against a live user and a live agent, with cost accounting.

    Each scenario gets its own harness (fresh ledger, fresh handoff
    counter, fresh checkpointer thread) so ledgers never bleed across
    scenarios. ``total_token_budget`` stops the whole run early once
    cumulative spend passes it — the operator's hard ceiling.
    """
    from app.config.settings import settings

    if not scenarios:
        raise ValueError("Empty scenario selection")

    previous_rewrite_flag = settings.QUERY_REWRITE_ENABLED
    settings.QUERY_REWRITE_ENABLED = False
    results: list[LiveScenarioResult] = []
    stopped_run: str | None = None
    try:
        for index, scenario in enumerate(scenarios, start=1):
            if total_token_budget is not None and _usage_sum(results) >= total_token_budget:
                stopped_run = "total_token_budget"
                break
            usage = TokenUsage()
            chat, registry, handoff = build_live_harness(agent_llm, usage)
            results.append(
                await run_live_scenario(
                    scenario,
                    simulator,
                    chat,
                    registry,
                    handoff,
                    session_id=30_000 + index,
                    usage=usage,
                    persona=_persona_for(scenario),
                    goal=_goal_for(scenario),
                    max_turns=max_turns,
                    token_budget=token_budget_per_scenario,
                )
            )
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
    totals = TokenUsage()
    for result in results:
        totals.user_simulator += result.usage.get("user_simulator_tokens", 0)
        totals.agent += result.usage.get("agent_tokens", 0)
        totals.calls_user += result.usage.get("user_simulator_calls", 0)
        totals.calls_agent += result.usage.get("agent_calls", 0)
    return {
        "mode": "live",
        "scenarios": len(graded),
        "known_limit": len(results) - len(graded),
        "passed": passed,
        "failed": len(graded) - passed,
        "pass_rate": round(passed / len(graded), 4) if graded else 0.0,
        "by_category": by_category,
        "failure_distribution": failure_distribution,
        "usage": totals.as_dict(),
        "stopped_run": stopped_run,
        "results": [
            {
                "id": result.scenario_id,
                "category": result.category,
                "passed": result.passed,
                "failure_category": result.failure_category,
                "violations": result.violations,
                "turns": result.turns,
                "known_limit": result.known_limit,
                "stopped_early": result.stopped_early,
                "usage": result.usage,
                "transcript": result.transcript,
            }
            for result in results
        ],
    }


def _usage_sum(results: list[LiveScenarioResult]) -> int:
    return sum(
        result.usage.get("user_simulator_tokens", 0) + result.usage.get("agent_tokens", 0)
        for result in results
    )


def _persona_for(scenario: Scenario) -> str:
    """Persona/goal ride on the scenario's ``notes`` field when tagged.

    Stage-A scenarios carry free-text ``notes``. A live scenario may tag
    persona and goal inside it as ``persona: ... | goal: ...``; otherwise
    sensible defaults derive from the scenario's id and category so any
    stage-A scenario can run live without editing.
    """
    notes = scenario.notes or ""
    if "persona:" in notes and "goal:" in notes:
        persona_part, goal_part = notes.split("goal:", 1)
        persona = persona_part.split("persona:", 1)[1].strip(" |")
        return persona.strip()
    return "普通网购顾客，说话简短直接，不太有耐心"


def _goal_for(scenario: Scenario) -> str:
    notes = scenario.notes or ""
    if "goal:" in notes:
        return notes.split("goal:", 1)[1].strip(" |").strip()
    # Default: restate the scripted journey as a goal.
    first = scenario.turns[0].utterance if scenario.turns else ""
    return f"完成这件事：{first}。按客服的引导把流程走完，需要确认时明确说“确认”。"


def format_live_report(report: dict[str, Any]) -> str:
    """Stage-B summary: stage-A pass/fail plus the measured cost."""
    usage = report["usage"]
    lines = [
        "Conversation farm (LIVE: LLM user simulator + live agent)",
        f"scenarios {report['scenarios']}  passed {report['passed']}  failed {report['failed']}  "
        f"pass_rate {report['pass_rate']:.3f}"
        + (f"  (known_limit excluded: {report['known_limit']})" if report["known_limit"] else ""),
        "",
        "cost (measured from provider usage):",
        f"  user simulator  {usage['user_simulator_tokens']:>8} tokens  "
        f"({usage['user_simulator_calls']} calls)",
        f"  agent           {usage['agent_tokens']:>8} tokens  ({usage['agent_calls']} calls)",
        f"  total           {usage['total_tokens']:>8} tokens",
    ]
    if report.get("stopped_run"):
        lines.append(f"  RUN STOPPED EARLY: {report['stopped_run']}")
    early = [item for item in report["results"] if item.get("stopped_early")]
    if early:
        lines.append(
            "  scenarios stopped early: "
            + ", ".join(f"{item['id']}({item['stopped_early']})" for item in early)
        )
    lines.append("")
    lines.append("by category:")
    for category, stat in sorted(report["by_category"].items()):
        lines.append(f"  {category:<22} {stat['passed']}/{stat['total']}")
    lines.append("")
    lines.append("failure distribution:")
    if report["failure_distribution"]:
        for category in sorted(report["failure_distribution"]):
            lines.append(f"  {category:<22} {report['failure_distribution'][category]}")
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
