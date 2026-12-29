"""Compare instrumented real-model runs. All durations are in milliseconds."""

import argparse
import json
from collections import Counter
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from app.tests.e2e.run_shopping_suites import SUITES
from app.tests.e2e.score_shopping import validate_recordings

MODEL_STAGES = ("route", "plan", "reply")


def timing(events):
    calls = [e for e in events if e["phase"] in MODEL_STAGES]
    chats = [e for e in events if e["phase"] == "chat"]
    if not calls or not chats or any("error" in e for e in calls):
        raise ValueError("Incomplete model timings")
    if any(not isfinite(e["ms"]) or e["ms"] < 0 for e in events):
        raise ValueError("Invalid duration")
    if any(
        type(e.get(k)) is not int or e[k] < 0
        for e in calls
        for k in ("prompt_tokens", "completion_tokens")
    ):
        raise ValueError("Cannot compare unreported model usage")
    model_turns = {e["turn"] for e in calls}
    chat_turns = {e["turn"] for e in chats}
    if len(chat_turns) != len(chats) or any(e["turn"] not in chat_turns for e in events):
        raise ValueError("Duplicate or missing chat timing")
    turns = sorted(t["ms"] for t in chats if t["turn"] in model_turns)
    if not turns or len(turns) != len(model_turns):
        raise ValueError("Unmatched turn and model events")
    stages = {
        key: round(sum(e["ms"] for e in events if e["phase"] == key), 2)
        for key in (*MODEL_STAGES, "store", "chat")
    }
    stages["other"] = round(stages["chat"] - sum(stages[p] for p in (*MODEL_STAGES, "store")), 2)
    prompt = sum(e["prompt_tokens"] for e in calls)
    completion = sum(e["completion_tokens"] for e in calls)
    return {
        "chat_requests": len(chats),
        "model_turns": len(turns),
        "model_turn_ms": turns,
        # Funnel spans overlap model and store events. Never add them to the
        # disjoint stage totals or include deterministic button presses here.
        "routing_layers": dict(
            Counter(
                e["layer"] for e in events if e["phase"] == "funnel" and e["turn"] in model_turns
            )
        ),
        "median_ms": median(turns),
        "p95_ms": turns[ceil(len(turns) * 0.95) - 1],
        "total_ms": stages["chat"],
        "stage_ms": stages,
        "model_ms": round(sum(stages[p] for p in MODEL_STAGES), 2),
        "calls": len(calls),
        "models": dict(Counter(e["model"] for e in calls)),
        "calls_by_stage": dict(Counter(e["phase"] for e in calls)),
        "tokens_by_stage": {
            p: sum(e["prompt_tokens"] + e["completion_tokens"] for e in calls if e["phase"] == p)
            for p in MODEL_STAGES
        },
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "tool_counts": dict(Counter(e["tool_count"] for e in calls if e["phase"] != "route")),
    }


def summarize(root):
    events, cases, contracts, failures = [], {}, {}, []
    for suite in SUITES:
        report = json.loads((root / (suite + ".report.json")).read_text())
        rows = json.loads((root / (suite + ".json")).read_text())
        validate_recordings(rows)
        if not report["live"] or not all(row["live"] for row in rows):
            raise ValueError("Live runs only")
        contracts[suite] = report["manifest"]
        trials = report["trials"]["records"]
        scores = {trial["case_id"]: trial for trial in trials}
        if (
            len(trials) != len(rows)
            or scores.keys() != contracts[suite].keys()
            or set(scores) != {r["case"]["case_id"] for r in rows}
        ):
            raise ValueError("Incomplete suite report")
        if not report["gate"]["passed"]:
            failures.append(suite)
        for r in rows:
            key = r["case"]["case_id"]
            if key in cases or r.get("planned_repeats", 1) != 1 or key not in contracts[suite]:
                raise ValueError("Expected one recording per case")
            item = timing(r["timings"])
            meta = r["response"]["metadata"]
            expected = len(r.get("turns", r.get("stages", [1])))
            if item["chat_requests"] != expected or item["calls"] != r["calls"]:
                raise ValueError("Incomplete chat or model calls")
            if any(
                item[k] != meta["usage"][k] or item[k] != scores[key][k]
                for k in ("prompt_tokens", "completion_tokens")
            ):
                raise ValueError("Incomplete calls or token accounting")
            item["passed"] = scores[key]["task_complete"]
            cases[key] = item
            events.extend([dict(e, turn=(key, e["turn"])) for e in r["timings"]])
    return contracts, {
        **timing(events),
        "cases": cases,
        "failed_gates": failures,
        "passed": sum(v["passed"] for v in cases.values()),
    }


def compare(before, after):
    old, a = summarize(before)
    new, b = summarize(after)
    if old != new:
        raise ValueError("Different task manifests")
    if a["models"].keys() != b["models"].keys() or len(a["models"]) != 1:
        raise ValueError("Expected the same single model")
    metrics = (
        "total_ms",
        "median_ms",
        "p95_ms",
        "calls",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    )
    return {
        "before": a,
        "after": b,
        "reduction_pct": {k: round(100 * (1 - b[k] / a[k]), 2) for k in metrics if a[k]},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = compare(args.before, args.after)
    args.output.write_text(json.dumps(result, indent=2))
    print(result["reduction_pct"])
    if result["after"]["failed_gates"]:
        raise SystemExit(1)
