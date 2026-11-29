"""Run the intent golden-set baseline (funnel: rules → recall → LLM).

LLM-tier eval — requires a configured embedding provider and an LLM
key (the residual long-tail cases call the LLM; everything the rules
and the exemplar library resolve costs at most one query embed).

The gate semantic: overall accuracy must clear --threshold. The layer
distribution in the report shows how much traffic the recall layer
absorbs before the LLM — the number that justifies the layer.

Usage:
    python scripts/run_intent_eval.py [--threshold 0.9] \
        [--cases PATH] [--limit 30] [--json PATH]
"""

import argparse
import asyncio
import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.evaluation.intent_eval import (  # noqa: E402
    format_report,
    load_intent_cases,
    run_intent_baseline,
)

logger = logging.getLogger(__name__)


def _threshold(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("threshold must be finite and between 0 and 1")
    return number


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run the intent golden-set baseline")
    parser.add_argument(
        "--threshold",
        type=_threshold,
        default=None,
        help="minimum overall accuracy to pass; omit for report-only",
    )
    parser.add_argument("--cases", type=str, default=None, help="golden set path")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="run only the first N cases (rate-limit-friendly sampling)",
    )
    parser.add_argument("--json", type=str, default=None, help="dump the report as JSON")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cases = load_intent_cases(args.cases)
    if not cases:
        logger.error("Invalid or empty intent golden set; no evaluation run")
        return 2
    try:
        report = await run_intent_baseline(cases, limit=args.limit)
        rendered = format_report(report)
        if args.json:
            Path(args.json).write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        print(rendered)
    except RuntimeError as exc:
        # Configuration errors are safe to echo (app-crafted messages only).
        logger.error("%s", exc)
        return 2
    except Exception:
        # Never echo exception strings: downstream failures may carry credentials.
        logger.exception("Intent eval failed")
        return 1

    if args.threshold is not None and report["accuracy"] < args.threshold:
        logger.error("accuracy %.3f below threshold %.3f", report["accuracy"], args.threshold)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
