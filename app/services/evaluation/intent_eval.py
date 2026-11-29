"""Intent golden-set baseline: measures the rules → recall → LLM funnel.

Unlike the keyless routing/retrieval evals, this one is LLM-tier: it
drives the real hybrid detector with a real embedding service, so the
report attributes every case to its terminal funnel layer
(``rule_based`` / ``vector_recall`` / ``llm_fallback`` / kept-rule
degradations). The headline numbers are overall accuracy — which must
not regress versus the rules-only funnel — and the layer distribution,
which shows how much traffic the recall layer absorbs before the LLM.

The golden set deliberately includes confusables ("退款多久能到账" is a
policy question, not a refund task; "怎么退一下款" is a how-to), so an
over-eager recall layer fails them visibly instead of silently
stealing routing from the rules.

Requires a configured embedding provider (EMBEDDING_PROVIDER) and an
LLM key for the residual long-tail cases; everything the rules and
exemplars resolve costs nothing beyond one query embed per case.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_INTENT_CASES_FILE = Path(__file__).parent / "intent_golden_set.json"


@dataclass
class IntentCase:
    """One labeled utterance with its expected intent label."""

    case_id: str
    category: str
    utterance: str
    expected: str


def load_intent_cases(path: str | Path | None = None) -> list[IntentCase]:
    """Load golden cases; missing/malformed data degrades to empty."""
    file_path = Path(path) if path else DEFAULT_INTENT_CASES_FILE
    if not file_path.exists():
        logger.error("Intent golden set not found (%s)", file_path)
        return []
    try:
        raw: list[dict[str, Any]] = json.loads(file_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Intent golden set unreadable (%s): %s", file_path, exc)
        return []

    cases: list[IntentCase] = []
    for index, item in enumerate(raw):
        try:
            cases.append(
                IntentCase(
                    case_id=str(item["id"]),
                    category=str(item.get("category", "misc")),
                    utterance=str(item["utterance"]),
                    expected=str(item["expected_intent"]),
                )
            )
        except (KeyError, TypeError) as exc:
            logger.warning("Skipping malformed intent case #%d: %s", index, exc)
    valid = [case for case in cases if case.utterance and case.expected]
    logger.info("Loaded %d intent golden cases", len(valid))
    return valid


async def run_intent_baseline(
    cases: list[IntentCase],
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the real hybrid funnel over the golden set and grade it.

    Builds the production wiring (real rule detector, real exemplar
    store with the configured embedding provider, real LLM leg via the
    settings chain). Raises RuntimeError when no embedding or LLM
    provider is configured — this eval is honest about needing keys.
    """
    if not cases:
        raise ValueError("Empty intent golden set")

    from app.config.settings import settings
    from app.services.embeddings import EmbeddingFactory
    from app.services.intent.exemplar_store import create_intent_exemplar_store
    from app.services.intent.hybrid import HybridIntentDetector
    from app.services.intent.llm_based import LLMIntentDetector
    from app.services.intent.rule_based import RuleBasedIntentDetector
    from app.services.llm.factory import LLMFactory

    embedding_service = EmbeddingFactory.create_from_settings()
    llm_service = LLMFactory.create_from_settings()
    if llm_service is None:
        raise RuntimeError("No LLM provider configured; intent eval requires an LLM key")
    if embedding_service is None:
        raise RuntimeError("No embedding provider configured; intent eval requires one")

    # Assembled directly, not via IntentFactory: the eval is the gate for
    # ENABLING the recall layer, so it runs with the store wired
    # regardless of the ambient INTENT_EXEMPLAR_ENABLED default.
    store = create_intent_exemplar_store(
        embedding_service,
        data_file=settings.INTENT_EXEMPLAR_DATA_FILE or None,
        threshold=settings.INTENT_EXEMPLAR_SIMILARITY_THRESHOLD,
        margin=settings.INTENT_EXEMPLAR_MARGIN,
        retry_backoff_seconds=settings.INTENT_EXEMPLAR_RETRY_BACKOFF_SECONDS,
    )
    detector = HybridIntentDetector(
        rule_based=RuleBasedIntentDetector(),
        llm_based=LLMIntentDetector(llm_service=llm_service),
        # Same default the factory path uses (no Settings field exists;
        # 0.7 is the production-arbitration threshold).
        confidence_threshold=0.7,
        exemplar_store=store,
    )

    selected = cases if limit is None or limit <= 0 else cases[:limit]

    per_layer: dict[str, dict[str, int]] = {}
    per_class: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []
    passed = 0

    for case in selected:
        result = await detector.detect_with_confidence(case.utterance)
        method = str((result.metadata or {}).get("method", "unknown"))
        got = result.intent.value
        ok = got == case.expected
        passed += 1 if ok else 0

        layer_stats = per_layer.setdefault(method, {"total": 0, "passed": 0})
        layer_stats["total"] += 1
        layer_stats["passed"] += 1 if ok else 0
        class_stats = per_class.setdefault(case.expected, {"total": 0, "passed": 0})
        class_stats["total"] += 1
        class_stats["passed"] += 1 if ok else 0
        if not ok:
            failures.append(
                {
                    "id": case.case_id,
                    "utterance": case.utterance,
                    "expected": case.expected,
                    "got": got,
                    "layer": method,
                    "confidence": round(result.confidence, 4),
                }
            )

    total = len(selected)
    return {
        "cases": total,
        "passed": passed,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "layer_distribution": {
            method: {
                "total": stats["total"],
                "passed": stats["passed"],
                "accuracy": round(stats["passed"] / stats["total"], 4),
                "share": round(stats["total"] / total, 4),
            }
            for method, stats in sorted(per_layer.items())
        },
        "per_expected_class": {
            label: {
                "total": stats["total"],
                "passed": stats["passed"],
                "accuracy": round(stats["passed"] / stats["total"], 4),
            }
            for label, stats in sorted(per_class.items())
        },
        "failures": failures,
    }


def format_report(report: dict[str, Any]) -> str:
    """Render the funnel table for terminal review."""
    lines = [
        f"intent golden set: {report['cases']} cases, accuracy {report['accuracy']:.1%}",
        "",
        "layer          total  passed  accuracy  share",
        "-------------  -----  ------  --------  -----",
    ]
    for method, stats in report["layer_distribution"].items():
        lines.append(
            f"{method:<13}  {stats['total']:>5}  {stats['passed']:>6}  "
            f"{stats['accuracy']:>7.1%}  {stats['share']:>4.0%}"
        )
    lines.append("")
    lines.append("per expected class:")
    for label, stats in report["per_expected_class"].items():
        lines.append(
            f"  {label:<16} {stats['passed']:>3}/{stats['total']:<3} ({stats['accuracy']:.0%})"
        )
    if report["failures"]:
        lines.append("")
        lines.append(f"failures ({len(report['failures'])}):")
        for failure in report["failures"]:
            lines.append(
                f"  [{failure['id']}] {failure['utterance']!r} "
                f"expected={failure['expected']} got={failure['got']} "
                f"layer={failure['layer']} conf={failure['confidence']}"
            )
    return "\n".join(lines)
