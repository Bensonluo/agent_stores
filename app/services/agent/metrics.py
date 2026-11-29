"""Agent-loop telemetry (the funnel's deepest serving layer).

The funnel counter (``chat_funnel_layers_total``) says how many turns
reached the agent layer; these metrics say how the layer performs. The
north star weights deep-funnel tool-loop users as the real
customer-service need, so layer health must be computable, not
anecdotal: outcome mix (answered / staged / exhausted / fallback to
the slot pipeline), per-tool success and error rates, and tool-call
depth per completed run.
"""

from prometheus_client import REGISTRY, Counter, Histogram

AGENT_LOOP_OUTCOMES = Counter(
    "agent_loop_outcomes_total",
    "Agent loop runs by terminal outcome",
    labelnames=["outcome"],
    registry=REGISTRY,
)

AGENT_TOOL_CALLS = Counter(
    "agent_tool_calls_total",
    "Tool calls executed inside the agent loop by result",
    labelnames=["tool", "outcome"],
    registry=REGISTRY,
)

AGENT_LOOP_TOOL_CALLS = Histogram(
    "agent_loop_tool_calls",
    "Tool calls per completed agent-loop run",
    buckets=(0, 1, 2, 3, 4, 6, 10),
    registry=REGISTRY,
)

# Two-stage tool selection (recall before schema injection): a "selected"
# share pinned at zero with the layer enabled means the index never
# builds or every query misses; "degraded" means the embedder is down.
TOOL_SELECTION_EVENTS = Counter(
    "tool_selection_events_total",
    "Two-stage tool-selection outcomes per agent turn",
    labelnames=["result"],
    registry=REGISTRY,
)


def record_tool_selection(result: str) -> None:
    """Record one two-stage selection outcome for the turn."""
    TOOL_SELECTION_EVENTS.labels(result=result).inc()


# Tool result contract (T3): a mismatch rate pinned at zero with contracts
# declared means nothing upstream drifted; a rising one means a handler
# or its upstream system changed shape and is now serving refuse-copies.
TOOL_RESULT_VALIDATION = Counter(
    "tool_result_validation_total",
    "Tool result contract checks by outcome",
    labelnames=["outcome"],
    registry=REGISTRY,
)


# Terminal outcome labels — renaming breaks dashboards and queries.
OUTCOME_ANSWERED = "answered"
OUTCOME_STAGED = "staged"
OUTCOME_BUDGET_EXHAUSTED = "budget_exhausted"
OUTCOME_STEPS_EXHAUSTED = "steps_exhausted"
OUTCOME_FALLBACK = "fallback"
OUTCOME_HANDOFF = "handoff"
OUTCOME_HANDOFF_FAILED = "handoff_failed"


def record_agent_outcome(outcome: str, tool_calls: int) -> None:
    """Record one completed agent run: its outcome and tool-call depth."""
    AGENT_LOOP_OUTCOMES.labels(outcome=outcome).inc()
    AGENT_LOOP_TOOL_CALLS.observe(tool_calls)
