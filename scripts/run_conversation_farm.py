"""Run the conversation farm (stage A: scripted multi-turn replay).

Keyless, offline, deterministic — replays scripted multi-turn journeys
through the real compiled dialogue graph and grades each one by its END
STATE (executed exactly once, nothing ran before confirmation, the
right order was touched) rather than by reply wording. Failures fall
into a fixed taxonomy (double_execute, confirm_lost, id_confusion...)
so the distribution can be compared across runs.

Run size is always caller-chosen. The default is a small sample; the
corpus can grow freely without making any single run longer.

Usage:
    python scripts/run_conversation_farm.py [--limit 20] \\
        [--category multi_intent] [--scenario refund-full-journey] \\
        [--cases PATH] [--threshold 0.9] [--json PATH]
"""

import argparse
import asyncio
import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.evaluation.conversation_farm import (  # noqa: E402
    format_farm_report,
    load_scenarios,
    run_farm,
    select_scenarios,
)

logger = logging.getLogger(__name__)


def _threshold(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("threshold must be finite and between 0 and 1")
    return number


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run the conversation farm (scripted replay)")
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="run at most N scenarios (default 20; 0 = all)",
    )
    parser.add_argument("--category", type=str, default=None, help="only this scenario category")
    parser.add_argument("--scenario", type=str, default=None, help="run exactly this scenario id")
    parser.add_argument("--cases", type=str, default=None, help="scenario corpus path")
    parser.add_argument(
        "--threshold",
        type=_threshold,
        default=None,
        help="minimum pass rate to pass; omit for report-only",
    )
    parser.add_argument("--json", type=str, default=None, help="dump the report as JSON")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    try:
        scenarios = select_scenarios(
            load_scenarios(args.cases),
            limit=args.limit,
            category=args.category,
            scenario_id=args.scenario,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        logger.error("Invalid scenario corpus; no farm run")
        return 2
    if not scenarios:
        logger.error("Scenario selection is empty (check --category / --scenario)")
        return 2

    try:
        report = await run_farm(scenarios)
        if args.json:
            Path(args.json).write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        print(format_farm_report(report))
    except Exception:
        # Never echo exception strings: downstream failures may carry credentials.
        logger.exception("Conversation farm run failed")
        return 1

    if args.threshold is not None and report["pass_rate"] < args.threshold:
        logger.error("pass rate %.3f below threshold %.3f", report["pass_rate"], args.threshold)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
