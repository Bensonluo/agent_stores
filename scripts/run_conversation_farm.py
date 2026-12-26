"""Run the conversation farm. The default is scripted multi-turn replay.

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

The separate visitor mode exercises the isolated Docker guest stream using
the configured model. It writes local evidence, never a production endpoint.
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
    DEFAULT_SCENARIO_FILE,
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
    parser = argparse.ArgumentParser(description="Run the conversation farm")
    parser.add_argument(
        "--mode",
        choices=("scripted", "live", "visitor"),
        default="scripted",
        help=(
            "scripted (default): fixed user lines, keyless, zero LLM calls; "
            "live: LLM simulator against an in-process agent; "
            "visitor: fixed customer messages and UI actions against local Docker (billable)"
        ),
    )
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
    visitor = parser.add_argument_group("visitor only")
    visitor.add_argument(
        "--from-run",
        type=Path,
        help="use an archived visitor script with --scenario and optionally --regrade",
    )
    visitor.add_argument(
        "--prior-status",
        action="append",
        choices=("failed", "review", "error", "passed"),
        help="select by the archived verdict in --from-run (repeat to include more statuses)",
    )
    visitor.add_argument(
        "--workers",
        type=int,
        choices=(2,),
        default=None,
        help="visitor runs use two paced workers; turns within each journey stay sequential",
    )
    visitor.add_argument(
        "--stop-after-errors",
        type=int,
        default=0,
        metavar="N",
        help="pause new journeys after N consecutive service errors",
    )
    visitor.add_argument(
        "--checkpoint", type=Path, help="append each finished journey to a new JSONL file"
    )
    visitor.add_argument("--html", type=Path, help="write an offline interactive report")
    visitor.add_argument(
        "--retry-errors-from",
        type=Path,
        help="select service errors from a previous JSONL run, using fresh visitors",
    )
    modes = visitor.add_mutually_exclusive_group()
    modes.add_argument(
        "--resume", action="store_true", help="only run unrecorded cases in --checkpoint"
    )
    modes.add_argument(
        "--regrade", action="store_true", help="grade --checkpoint without any API calls"
    )
    # Live-mode cost ceilings. Defaults are deliberately small: live mode
    # is a sampling instrument, not a regression gate.
    parser.add_argument(
        "--max-turns",
        type=int,
        default=8,
        help="live: maximum user turns per scenario (default 8)",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=20_000,
        help="live: per-scenario token budget; the scenario stops when exceeded (default 20000)",
    )
    parser.add_argument(
        "--total-token-budget",
        type=int,
        default=100_000,
        help="live: whole-run token budget; the run stops when exceeded (default 100000)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    if args.mode == "visitor":
        from scripts.visitor_farm.run import main as visitor_main

        return await visitor_main(args)
    if (
        args.workers is not None
        or args.prior_status
        or args.from_run
        or args.stop_after_errors
        or args.checkpoint
        or args.html
        or args.resume
        or args.regrade
        or args.retry_errors_from
    ):
        parser.error("Visitor options need --mode visitor")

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
        from scripts.visitor_farm.archive import RunArchive

        ids = {scenario.id for scenario in scenarios}
        corpus = json.loads(Path(args.cases or DEFAULT_SCENARIO_FILE).read_text(encoding="utf-8"))
        batch = RunArchive(args.mode, [item for item in corpus if item["id"] in ids])
        if args.mode == "live":
            from app.services.evaluation.conversation_farm_live import (
                LiveUserSimulator,
                format_live_report,
                run_live_farm,
            )
            from app.services.llm.factory import LLMFactory

            # Both sides are real in live mode: the agent under test and
            # the customer it talks to. A live user against a scripted
            # stub yields nothing worth reading.
            agent_llm = LLMFactory.create_from_settings()
            light_llm = LLMFactory.create_light_from_settings(agent_llm)
            report = await run_live_farm(
                scenarios,
                LiveUserSimulator(light_llm),
                agent_llm,
                max_turns=args.max_turns,
                token_budget_per_scenario=args.token_budget,
                total_token_budget=args.total_token_budget,
            )
            renderer = format_live_report
        else:
            report = await run_farm(scenarios)
            renderer = format_farm_report
        for result in report["results"]:
            batch.result(result)
            for step, turn in enumerate(result.get("transcript", []), 1):
                batch.event(
                    {"id": result["id"], "step": step, "event": "transcript", "response": turn}
                )
        batch.finish(report)
        if args.json:
            Path(args.json).write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        print(renderer(report))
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
