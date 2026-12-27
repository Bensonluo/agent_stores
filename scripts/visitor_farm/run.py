"""Visit only the loopback dev API. Checkpoints contain no live browser state."""

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import httpx

from .archive import RunArchive
from .cases import MAX_BATCH_CASES, Journey, load_journeys, signature
from .grading import error_kind, grade, render, summarize
from .transport import BASE, ROOT, Pace, Row, play

_LOCK_TARGET = Path(__file__)


class NotReady(ValueError):
    """A failed readiness check must not become a failed journey."""


def read_checkpoint(path: Path) -> dict[str, Row]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError("Duplicate result in checkpoint")
            rows[row["id"]] = row
    return rows


async def collect(
    cases: Sequence[Journey],
    workers: int = 2,
    checkpoint: Path | None = None,
    resume: bool = False,
    stop_after_errors: int = 0,
    archive: RunArchive | None = None,
) -> list[Row]:
    """On the macOS/Linux dev host, don't let two CLI runs double the shared budget."""
    with _LOCK_TARGET.open("rb") as lock:
        if sys.platform != "win32":
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("A visitor farm is already running in this checkout") from exc
        return await _collect(cases, workers, checkpoint, resume, stop_after_errors, archive)


async def _collect(
    cases: Sequence[Journey],
    workers: int,
    checkpoint: Path | None,
    resume: bool,
    stop_after_errors: int,
    archive: RunArchive | None,
) -> list[Row]:
    if workers != 2 or not 1 <= len(cases) <= MAX_BATCH_CASES:
        raise ValueError("Invalid visitor run size")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate visitor case")
    if resume and not checkpoint:
        raise ValueError("Resume needs a checkpoint")
    if not 0 <= stop_after_errors <= 200 or (stop_after_errors and not (checkpoint or archive)):
        raise ValueError("Stopping early needs a checkpoint and a threshold of 1-200")
    rows = read_checkpoint(checkpoint) if resume and checkpoint else {}
    for case in cases:
        if case.id in rows and rows[case.id]["input"] != signature(case):
            raise ValueError(f"Changed inputs for {case.id}; use a fresh checkpoint")
        if case.id in rows and archive:
            rows[case.id]["evidence_source"] = "checkpoint"
            archive.result(rows[case.id])
    queue = asyncio.Queue[Journey]()
    for case in cases:
        if case.id not in rows:
            queue.put_nowait(case)
    if queue.empty():
        return [rows[c.id] for c in cases]
    async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
        try:
            ready = (await client.get(ROOT + "/ready")).raise_for_status().json()
        except httpx.HTTPStatusError as exc:
            raise NotReady(f"http_{exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise NotReady(type(exc).__name__) from exc
        if (
            not isinstance(ready, dict)
            or ready.get("status") != "ready"
            or ready.get("chat") != "initialized"
        ):
            raise NotReady("not_ready")
    pace = Pace()
    count = len(cases) - queue.qsize()
    errors = 0
    paused = False

    async def worker() -> None:
        nonlocal count, errors, paused
        while not paused and not queue.empty():
            case = queue.get_nowait()
            start = time.monotonic()
            async with httpx.AsyncClient(
                base_url=BASE,
                headers={"Origin": "http://127.0.0.1:3003", "X-Rag-Guest": "1"},
                trust_env=False,
                timeout=httpx.Timeout(150, connect=8),
            ) as client:
                if archive:
                    row = await play(client, case, pace, archive.event)
                else:
                    row = await play(client, case, pace)
            row.update(input=signature(case), elapsed=round(time.monotonic() - start, 2))
            if archive:
                archive.result(row)
            if stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
            rows[case.id] = row
            count += 1
            result = grade(case, row)
            errors = errors + 1 if result["status"] == "error" else 0
            if errors:
                # The API can encode an upstream model throttle as a stream
                # failure rather than an HTTP 429. Cool down both workers
                # before another journey consumes a model call.
                provider_interruption = row.get("error") in {"ExternalServiceError", "TimeoutError"}
                pace.defer(min(60, 30 * errors) if provider_interruption else min(30, 5 * errors))
            if stop_after_errors and errors >= stop_after_errors:
                paused = True
            print(
                f"[{count}/{len(cases)}] {case.id} {len(row['turns'])}/{len(case.turns)} {result['status']} {row['elapsed']}s",
                flush=True,
            )

    # A parent archive is a read-only checkpoint. Only explicit external
    # checkpoints are appended to in place.
    copy_only = resume and archive is not None and archive.manifest["source_run"]
    stream = (
        checkpoint.open("a" if resume else "x", encoding="utf-8")
        if checkpoint and not copy_only
        else None
    )
    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(workers):
                group.create_task(worker())
    finally:
        if stream:
            stream.close()
    return [rows[c.id] for c in cases if c.id in rows]


def sample(cases: Sequence[Journey], limit: int) -> list[Journey]:
    """Take at least one case per category before repeating a category."""
    if limit < 0:
        raise ValueError("Negative case limit")
    buckets: dict[str, list[Journey]] = {}
    for c in cases:
        buckets.setdefault(c.category, []).append(c)
    order = [
        group[i]
        for i in range(max(map(len, buckets.values()), default=0))
        for group in buckets.values()
        if i < len(group)
    ]
    return order[: limit or None]


async def main(args: argparse.Namespace) -> int:
    try:
        previous: Row = {}
        verdicts: dict[str, str] = {}
        statuses = set(getattr(args, "prior_status", None) or [])
        if statuses and not args.from_run:
            raise ValueError("Archived verdicts require --from-run")
        if args.from_run:
            if args.cases or args.retry_errors_from:
                raise ValueError("Use --from-run with a single archived case set")
            args.cases = args.from_run / "cases.json"
            if args.regrade or args.resume:
                if args.checkpoint:
                    raise ValueError("Do not override an archived checkpoint")
                args.checkpoint = args.from_run / "results.jsonl"
            prior_report = args.from_run / "report.json"
            if prior_report.exists():
                previous = json.loads(prior_report.read_text(encoding="utf-8"))
                verdicts = {r["id"]: r["status"] for r in previous["results"]}
            if statuses and not verdicts:
                raise ValueError("Archived report missing or empty")
            if any(
                Path(p).resolve().is_relative_to(args.from_run.resolve())
                for p in (
                    args.json,
                    args.html,
                    None if args.regrade or args.resume else args.checkpoint,
                )
                if p
            ):
                raise ValueError("Keep the original run unchanged")
        if (args.resume or args.regrade) and not args.checkpoint:
            raise ValueError("Use --checkpoint with --resume or --regrade")
        paths = [
            Path(p).resolve()
            for p in (args.json, args.checkpoint, args.html, args.retry_errors_from, args.cases)
            if p
        ]
        if len(set(paths)) != len(paths):
            raise ValueError("Inputs and outputs need distinct paths")
        cases = [
            case
            for case in load_journeys(args.cases)
            if (not args.category or case.category == args.category)
            and (not args.scenario or case.id == args.scenario)
            and (not statuses or verdicts.get(case.id) in statuses)
        ]
        if args.retry_errors_from:
            prior = read_checkpoint(args.retry_errors_from)
            cases = [
                c for c in cases if c.id in prior and grade(c, prior[c.id])["status"] == "error"
            ]
            previous = summarize(cases, [prior[c.id] for c in cases], run_kind="offline_regrade")
        selected = sample(cases, args.limit)
        if not selected:
            raise ValueError("No matching journeys")
        if len(selected) > MAX_BATCH_CASES and not args.regrade:
            print(
                f"Maximum {MAX_BATCH_CASES} journeys per live batch. Choose --cases, --category or --limit.",
                file=sys.stderr,
            )
            return 2
        cancelled = False
        readiness_error = ""
        archive = None
        if args.regrade:
            run_kind = "offline_regrade"
            saved = read_checkpoint(args.checkpoint)
            rows = [saved[c.id] for c in selected if c.id in saved]
        else:
            run_kind = (
                "resume"
                if args.resume
                else "fresh_replay"
                if args.from_run or args.retry_errors_from
                else "fresh"
            )
            archive = RunArchive.visitor(selected, source=args.from_run)
            print(
                f"Local Docker, two paced workers, {len(selected)} journeys, at most {sum(len(c.turns) for c in selected)} steps. Model calls may incur costs.",
                flush=True,
            )
            try:
                rows = await collect(
                    selected, 2, args.checkpoint, args.resume, args.stop_after_errors, archive
                )
            except (asyncio.CancelledError, NotReady) as exc:
                # Ctrl-C cancels in-flight requests and stops assigning new
                # journeys. Finalize only completed receipts; event records
                # still locate the interrupted step.
                cancelled = isinstance(exc, asyncio.CancelledError)
                if isinstance(exc, NotReady):
                    readiness_error = str(exc)
                saved = read_checkpoint(archive.path / "results.jsonl")
                rows = [saved[case.id] for case in selected if case.id in saved]
        report = summarize(selected, rows, allow_partial=True, run_kind=run_kind, previous=previous)
        if args.from_run:
            report["source_run"] = args.from_run.name
        if report["not_run"]:
            message = f"还有 {len(report['not_run'])} 个场景缺少记录，不计入统计。"
            report["notes"] = [message]
            print(message)
        if archive:
            if cancelled:
                report.setdefault("notes", []).append("用户主动停止，未继续发送请求。")
            if readiness_error:
                report["run_error"] = {
                    "stage": "ready",
                    "kind": error_kind(readiness_error),
                    "code": readiness_error,
                }
                message = f"本地开发站就绪检查失败（{readiness_error}），未发起新的场景请求。"
                report.setdefault("notes", []).append(message)
                print(message, file=sys.stderr)
            archive.finish(report)
        if args.json:
            Path(args.json).write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )
        if args.html:
            from .report import html_report

            args.html.write_text(html_report(report), encoding="utf-8")
        print(render(report))
        if cancelled:
            return 130
        if readiness_error:
            return 2
        if (
            report["not_run"]
            or report["error"]
            or (args.threshold is not None and report["pass_rate"] < args.threshold)
        ):
            return 1
        return 0
    except (OSError, KeyError, TypeError, ValueError, httpx.HTTPError, ExceptionGroup) as exc:
        print(
            f"Visitor run failed ({type(exc).__name__}). Check the cases, output paths, checkpoint and local Docker readiness.",
            file=sys.stderr,
        )
        return 2
