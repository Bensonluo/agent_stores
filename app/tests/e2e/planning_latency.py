"""Local chat and model latency diagnostics for the shopping planning suites.

Durations are in milliseconds. Each stage counts its own spans. The enclosing
chat and funnel spans overlap other work, so only chat spans measure user time.
Tool counts describe model proposals, not confirmed executions or stock changes.
"""

import argparse
import json
from collections import Counter, defaultdict
from math import ceil, isfinite
from pathlib import Path
from statistics import median

_MODEL = ("route", "plan", "reply", "auxiliary")
_STAGES = (*_MODEL, "store", "funnel", "chat")
_TOP = 5


def _stats(values):
    times = sorted(values)
    n = len(times)
    return {
        "count": n,
        "total_ms": round(sum(times), 2),
        "p50_ms": median(times) if n else None,
        "p95_ms": times[ceil(0.95 * n) - 1] if n else None,
        "max_ms": times[-1] if n else None,
    }


def _usage(calls):
    """A partial token count must not look like a cheaper model run."""
    fields = ("prompt_tokens", "completion_tokens")
    missing = sum(
        any(type(call.get(k)) is not int or call[k] < 0 for k in fields) for call in calls
    )
    totals = {k: sum(call[k] for call in calls) if calls and not missing else None for k in fields}
    return {
        "calls": len(calls),
        **totals,
        "total_tokens": sum(totals.values()) if calls and not missing else None,
        "missing_usage_calls": missing,
        "truncated_calls": sum(c.get("truncated") is True for c in calls),
        "unknown_finish_calls": sum(c.get("truncated") is None for c in calls),
        "error_calls": sum("error" in c for c in calls),
    }


def _tools(calls):
    repeats = Counter(name for c in calls for name in c.get("repeated_tools", []))
    return {
        "tool_requests": sum(len(c.get("tools", [])) for c in calls),
        "repeated_tool_requests": sum(repeats.values()),
        "repeated_tools": dict(repeats.most_common(_TOP)),
        "unparsed_tool_requests": sum(c.get("unparsed_tools", 0) for c in calls),
        "untracked_tool_requests": sum(
            len(c.get("tools", [])) for c in calls if "repeated_tools" not in c
        ),
    }


def _stage(event):
    return "auxiliary" if event.get("auxiliary") else event["phase"]


def profile(rows):
    """Profile independent case recordings, keeping repeated trial turns separate.

    The top five cases and turns are ordered by elapsed chat time. A case can
    have more than one chat. Unmeasured scripted trials have null percentiles.
    """
    stages = {key: [] for key in _STAGES}
    turns, cases = [], []
    missing_chats = 0
    for row in rows:
        label = row.get("case_id") or row["case"]["case_id"]
        events = row.get("timings") or []
        groups = defaultdict(list)
        for event in events:
            ms = event["ms"]
            if type(ms) not in (float, int) or not isfinite(ms) or ms < 0:
                raise ValueError("Invalid span duration")
            stages[_stage(event)].append(event)
            groups[event["turn"]].append(event)
        elapsed = []
        for number, spans in groups.items():
            chats = [s["ms"] for s in spans if s["phase"] == "chat"]
            if not chats:
                missing_chats += 1
                continue
            if len(chats) > 1:
                raise ValueError("Duplicate chat timing within a case turn")
            elapsed.append(chats[0])
            calls = [s for s in spans if _stage(s) in _MODEL]
            turns.append(
                {
                    "case_id": label,
                    "turn": number,
                    "ms": chats[0],
                    "stage_ms": {
                        k: round(sum(s["ms"] for s in spans if _stage(s) == k), 2)
                        for k in (*_MODEL, "store")
                    },
                    "slowest_call_ms": max((s["ms"] for s in calls), default=None),
                    **_usage(calls),
                    **_tools(calls),
                }
            )
        if elapsed:
            cases.append({"case_id": label, **_stats(elapsed)})

    calls = [event for k in _MODEL for event in stages[k]]
    return {
        **_stats(t["ms"] for t in turns),
        **_usage(calls),
        **_tools(calls),
        "cases": len(rows),
        "cases_without_timings": len(rows) - len(cases),
        "unmatched_turns": missing_chats,
        "model_turn_latency": _stats(t["ms"] for t in turns if t["calls"]),
        "repeated_tool_turns": sum(t["repeated_tool_requests"] > 0 for t in turns),
        "stages": {
            key: {
                **_stats(s["ms"] for s in spans),
                **(_usage(spans) if key in _MODEL else {}),
            }
            for key, spans in stages.items()
        },
        "slowest_turns": sorted(turns, key=lambda t: -t["ms"])[:_TOP],
        "slowest_cases": sorted(cases, key=lambda c: -c["total_ms"])[:_TOP],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recording", type=Path, help="Local JSON list of shopping trials")
    args = cli.parse_args()
    print(json.dumps(profile(json.loads(args.recording.read_text(encoding="utf-8"))), indent=2))
