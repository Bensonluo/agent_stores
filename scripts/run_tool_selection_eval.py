"""Run the tool-selection golden-set baseline (recall vs. registry size).

LLM-tier eval — requires a configured embedding provider (no LLM key
needed: this grades the recall stage alone, which never calls a model).
Runs the generated catalog at 15 / 50 / 100 / 150 tools and prints the
recall curve plus the prompt-size cost the layer saves.

The gate semantic: ``recall@k`` at the largest size must clear
--threshold. Recall below that means the narrowed prompt would starve
the model of the right tool, and the layer must stay disabled.

Usage:
    python scripts/run_tool_selection_eval.py [--threshold 0.9] \\
        [--cases PATH] [--sizes 15,50,100,150] [--top-k 8] [--limit 40] [--json PATH]
"""

import argparse
import asyncio
import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.evaluation.tool_selection_eval import (  # noqa: E402
    format_report,
    load_tool_cases,
    run_tool_selection_baseline,
)

logger = logging.getLogger(__name__)


def _threshold(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("threshold must be finite and between 0 and 1")
    return number


def _sizes(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("sizes must be comma-separated integers") from exc
    if not parsed or any(size < 1 for size in parsed):
        raise argparse.ArgumentTypeError("sizes must be positive integers")
    return parsed


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run the tool-selection golden-set baseline")
    parser.add_argument(
        "--threshold",
        type=_threshold,
        default=None,
        help="minimum recall@k at the largest size to pass; omit for report-only",
    )
    parser.add_argument("--cases", type=str, default=None, help="golden set path")
    parser.add_argument(
        "--sizes",
        type=_sizes,
        default=(15, 50, 100, 150),
        help="comma-separated registry sizes to measure (default 15,50,100,150)",
    )
    parser.add_argument("--top-k", type=int, default=8, help="candidates recalled per query")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="run only the first N cases (rate-limit-friendly sampling)",
    )
    parser.add_argument("--json", type=str, default=None, help="dump the report as JSON")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cases = load_tool_cases(args.cases)
    if not cases:
        logger.error("Invalid or empty tool-selection golden set; no evaluation run")
        return 2
    try:
        from app.services.embeddings import EmbeddingFactory

        embedding_service = EmbeddingFactory.create_from_settings()
        report = await run_tool_selection_baseline(
            cases,
            embedding_service,
            sizes=args.sizes,
            top_k=args.top_k,
            limit=args.limit,
        )
        rendered = format_report(report)
        if args.json:
            Path(args.json).write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        print(rendered)
    except Exception:
        # Never echo exception strings: downstream failures may carry credentials.
        logger.exception("Tool-selection eval failed")
        return 1

    if args.threshold is not None:
        largest = str(max(args.sizes))
        recall = report["arms"][largest][f"recall@{args.top_k}"]
        if recall < args.threshold:
            logger.error(
                "recall@%d at size %s is %.3f, below threshold %.3f",
                args.top_k,
                largest,
                recall,
                args.threshold,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
