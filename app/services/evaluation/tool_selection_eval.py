"""Tool-selection golden-set baseline: recall vs. registry size.

Measures the recall stage of two-stage tool selection over the
generated catalog at several registry sizes (15 / 50 / 100 / 150). The
curve is the evidence for the layer: with a handful of tools full
injection is fine, and the interesting question is how recall holds up
as the registry grows and full-schema injection would otherwise bloat
the prompt.

Two headline numbers per size:

- ``recall@k`` — share of cases whose expected tool is among the
  ``top_k`` recalled candidates (the recall stage's whole job);
- prompt token proxy — characters of tool schema text the model would
  see under full injection versus narrowed injection, the cost the
  layer saves.

Every case is embedded once per size (the index rebuilds per size
because the registry differs), so a full curve run is
``sum(sizes) + len(cases) * len(sizes)`` embedding calls.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TOOL_CASES_FILE = Path(__file__).parent / "tool_selection_golden_set.json"
DEFAULT_SIZES: tuple[int, ...] = (15, 50, 100, 150)


@dataclass
class ToolCase:
    """One labeled utterance with the tool it should resolve to."""

    case_id: str
    category: str
    utterance: str
    expected_tool: str


def load_tool_cases(path: str | Path | None = None) -> list[ToolCase]:
    """Load golden cases; missing/malformed data degrades to empty."""
    file_path = Path(path) if path else DEFAULT_TOOL_CASES_FILE
    if not file_path.exists():
        logger.error("Tool-selection golden set not found (%s)", file_path)
        return []
    try:
        raw: list[dict[str, Any]] = json.loads(file_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Tool-selection golden set unreadable (%s): %s", file_path, exc)
        return []

    cases: list[ToolCase] = []
    for index, item in enumerate(raw):
        try:
            cases.append(
                ToolCase(
                    case_id=str(item["id"]),
                    category=str(item.get("category", "direct")),
                    utterance=str(item["utterance"]),
                    expected_tool=str(item["expected_tool"]),
                )
            )
        except (KeyError, TypeError) as exc:
            logger.warning("Skipping malformed tool-selection case #%d: %s", index, exc)
    valid = [case for case in cases if case.utterance and case.expected_tool]
    logger.info("Loaded %d tool-selection golden cases", len(valid))
    return valid


def _schema_chars(registry: Any, names: set[str] | None = None) -> int:
    """Characters of schema text the model would see for this injection."""
    return sum(
        len(json.dumps(schema, ensure_ascii=False))
        for schema in registry.to_function_schemas(names)
    )


async def run_tool_selection_baseline(
    cases: list[ToolCase],
    embedding_service: Any,
    *,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    top_k: int = 8,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run recall over the generated catalog at each registry size.

    A case whose expected tool is not present at a given registry size
    (the catalog truncates in declaration order) is excluded from that
    size's denominator — it cannot be recalled, by construction — and
    counted separately under ``not_in_registry``.
    """
    from app.services.agent.tool_catalog import GeneratedToolStore, build_generated_registry
    from app.services.agent.tool_index import ToolSelectionIndex

    if not cases:
        raise ValueError("Empty tool-selection golden set")
    selected = cases if limit is None or limit <= 0 else cases[:limit]

    arms: dict[str, Any] = {}
    for size in sizes:
        registry = build_generated_registry(GeneratedToolStore(), max_tools=size)
        present = {tool.name for tool in registry.exportable_tools()}
        index = ToolSelectionIndex(embedding_service, registry, top_k=top_k)
        eligible = [case for case in selected if case.expected_tool in present]

        hits = 0
        top1 = 0
        failures: list[dict[str, Any]] = []
        narrowed_chars_total = 0
        for case in eligible:
            names = await index.select(case.utterance)
            # Average narrowed-prompt cost across every case the layer
            # actually serves — a per-case sample is not representative.
            narrowed_chars_total += _schema_chars(registry, set(names)) if names else 0
            if case.expected_tool in names:
                hits += 1
                if names and names[0] == case.expected_tool:
                    top1 += 1
            else:
                failures.append(
                    {
                        "id": case.case_id,
                        "utterance": case.utterance,
                        "expected": case.expected_tool,
                        "recalled": names,
                    }
                )
        denominator = len(eligible)
        full_chars = _schema_chars(registry)
        arms[str(size)] = {
            "eligible_cases": denominator,
            "not_in_registry": len(selected) - denominator,
            f"recall@{top_k}": round(hits / denominator, 4) if denominator else 0.0,
            "recall@1": round(top1 / denominator, 4) if denominator else 0.0,
            "full_injection_chars": full_chars,
            "narrowed_injection_chars_avg": (
                round(narrowed_chars_total / denominator) if denominator else 0
            ),
            "failures": failures,
        }
    return {
        "cases": len(selected),
        "top_k": top_k,
        "sizes": list(sizes),
        "arms": arms,
    }


def format_report(report: dict[str, Any]) -> str:
    """Render the size curve for terminal review."""
    top_k = report["top_k"]
    lines = [
        f"tool-selection golden set: {report['cases']} cases, top_k={top_k}",
        "",
        f"size  eligible  recall@{top_k}  recall@1  full_chars  narrowed_avg_chars",
        "----  --------  ----------  --------  ----------  ------------------",
    ]
    for size, stats in report["arms"].items():
        lines.append(
            f"{size:>4}  {stats['eligible_cases']:>8}  "
            f"{stats[f'recall@{top_k}']:>10.1%}  {stats['recall@1']:>8.1%}  "
            f"{stats['full_injection_chars']:>10}  {stats['narrowed_injection_chars_avg']:>18}"
        )
    for size, stats in report["arms"].items():
        if stats["failures"]:
            lines.append("")
            lines.append(f"failures at size {size} ({len(stats['failures'])}):")
            for failure in stats["failures"][:10]:
                lines.append(
                    f"  [{failure['id']}] {failure['utterance']!r} "
                    f"expected={failure['expected']} recalled={failure['recalled']}"
                )
            if len(stats["failures"]) > 10:
                lines.append(f"  ... {len(stats['failures']) - 10} more")
    return "\n".join(lines)
