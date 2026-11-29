"""Intent-funnel metrics.

The hybrid detector arbitrates four terminal verdict paths (rule
short-circuit, exemplar recall, LLM fallback, keep-rule degradation).
Without counters the funnel is invisible: a vector-recall share pinned
at zero means the exemplar table never built or the threshold is wrong;
an LLM share that grows means the rules and exemplars are missing the
traffic the budget was sized for. Alert shape:
``intent_layer_total{layer="llm_fallback"} / intent_layer_total``.
"""

from prometheus_client import REGISTRY, Counter

# Metrics belong to the process, not to an individual object graph —
# defining them once avoids duplicate-registration errors when multiple
# app instances or test clients import this module.
INTENT_LAYER_TOTAL = Counter(
    "intent_layer_total",
    "Terminal intent-detection verdicts by funnel layer",
    ["layer"],
    registry=REGISTRY,
)
INTENT_EXEMPLAR_BUILD_FAILURES = Counter(
    "intent_exemplar_build_failures_total",
    "Exemplar table bulk-embed failures entering backoff (no permanent latch)",
    registry=REGISTRY,
)
