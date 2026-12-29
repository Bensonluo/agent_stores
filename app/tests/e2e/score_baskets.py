"""Score a complete set of disjoint basket recordings, without making model calls."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path

from app.tests.e2e.basket_eval import CASES, OFFERS, grade, oracle
from app.tests.e2e.planning_latency import profile

GROUPS = {
    "composition": ("exact", "quantity", "variants"),
    "allocation": ("uneven", "caps", "penny"),
    "merchants": ("three_sellers", "same", "different", "pinned", "split", "same_impossible"),
}
_MODEL_PHASES = ("route", "plan", "reply")


def load_groups(paths):
    by_case = {}
    for path in paths:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty list of basket trials")
        for row in rows:
            name = row["case_id"]
            if name not in CASES or name in by_case:
                raise ValueError("Unknown or duplicate basket case")
            if type(row["live"]) is not bool:
                raise ValueError("Missing live/scripted mode")
            by_case[name] = row
    if by_case.keys() != CASES.keys():
        raise ValueError(f"Missing basket cases: {sorted(CASES.keys() - by_case.keys())}")
    if len({r["live"] for r in by_case.values()}) != 1:
        raise ValueError("Mixed live and scripted trials")
    return [by_case[key] for key in CASES]


def _requests(row, task):
    """Use the harness clock around the first API request, including timeouts.

    Keep the nested ASGI clock separate. Further button requests are measured by
    the transport, and must never drive the distribution of planning times.
    """
    name, ms, events = row["case_id"], row["ms"], row["timings"]
    if type(ms) not in (float, int) or not isfinite(ms) or ms < 0:
        raise ValueError("Invalid initial request duration")
    chats = [e for e in events if e["phase"] == "chat"]
    if row["live"]:
        calls = sum(e["phase"] in _MODEL_PHASES for e in events)
        if type(row["calls"]) is not int or row["calls"] != calls:
            raise ValueError(f"Incomplete model call accounting for {name}")
        expected = list(range(1, len(chats) + 1))
        if (
            not chats
            or type(chats[0]["ms"]) not in (float, int)
            or not isfinite(chats[0]["ms"])
            or chats[0]["ms"] < 0
            or [e["turn"] for e in chats] != expected
            or any(type(e["turn"]) is not int or e["turn"] not in expected for e in events)
            or len(chats) > (5 if task.checkout else 1)
            or (row["checks"].get("split_settlement") and len(chats) != 5)
        ):
            raise ValueError(f"Incomplete or unexpected chat timings for {name}")
    elif events or row["calls"] is not None:
        raise ValueError("Scripted trials cannot report model timings")
    first = [e for e in events if e["turn"] == 1 and e["phase"] != "chat"]
    first.append({"phase": "chat", "turn": 1, "ms": ms})
    later = [e for e in events if e["turn"] > 1]
    return first, later, chats[0]["ms"] if chats else None


def _case(row, task, first, later, asgi_ms):
    checks = row["checks"]
    expected = set(grade(task, {})[0]) | {"response", "read_only"}
    if task.checkout:
        expected.add("split_settlement")
    if (
        checks.keys() != expected
        or not all(type(v) is bool for v in checks.values())
        or row["passed"] is not all(checks.values())
        or (row["passed"] and row.get("error"))
    ):
        raise ValueError(f"Inconsistent checks for {row['case_id']}")
    picks = row["offers"]
    if not isinstance(picks, list) or any(
        not isinstance(option, list)
        or any(type(i) is not int or not 0 <= i < len(OFFERS) for i in option)
        for option in picks
    ):
        raise ValueError("Expected anonymous fixture indices")
    totals = oracle(task)
    minimum = min(totals.values())
    planning_ok = all(v for k, v in checks.items() if k != "split_settlement")
    if planning_ok and (
        (task.gap and picks)
        or (not task.gap and (not picks or totals.get(tuple(picks[0])) != minimum))
    ):
        raise ValueError("Inconsistent basket selection")
    settlement_status = None
    if task.checkout:
        if not planning_ok:
            if checks["split_settlement"] or later:
                raise ValueError("Unexpected settlement after failed planning")
            settlement_status = "skipped"
        else:
            settlement_status = "passed" if checks["split_settlement"] else "failed"
    p = profile([{"case_id": row["case_id"], "timings": first}])
    return {
        "passed": row["passed"],
        "planning_passed": planning_ok,
        "checks": checks,
        "failed": [k for k, v in checks.items() if not v],
        "request_error": bool(row.get("error")),
        "budget_minor": task.budget,
        "minimum_minor": minimum,
        "expected_gap_minor": task.gap,
        "fixture_picks": picks,
        "ms": row["ms"],
        "asgi_ms": asgi_ms,
        "calls": p["calls"] if row["live"] else None,
        "total_tokens": p["total_tokens"],
        "stage_ms": p["slowest_turns"][0]["stage_ms"],
        "repeated_tool_requests": p["repeated_tool_requests"],
        "truncated_calls": p["truncated_calls"],
        "settlement_status": settlement_status,
        "settlement_requests": sum(e["phase"] == "chat" for e in later) if row["live"] else None,
    }


def _latency(rows):
    p = profile(rows)
    # Avoid duplicating top turn details already present in the case evidence.
    p.pop("slowest_cases")
    p["slowest_turns"] = [
        {key: t[key] for key in ("case_id", "turn", "ms", "slowest_call_ms")}
        for t in p["slowest_turns"]
    ]
    return p


def score(paths):
    rows = load_groups(paths)
    cases, initial, settlement = {}, [], []
    models = set()
    for row in rows:
        name = row["case_id"]
        task = CASES[name]
        first, later, asgi_ms = _requests(row, task)
        cases[name] = _case(row, task, first, later, asgi_ms)
        initial.append({"case_id": name, "timings": first})
        if later:
            settlement.append({"case_id": name, "timings": later})
        models.update(e["model"] for e in row["timings"] if e.get("model"))
    if len(models) > 1:
        raise ValueError("Mixed model recordings")
    checks = Counter(k for case in cases.values() for k in case["checks"])
    failures = {k: c["failed"] for k, c in cases.items() if not c["passed"]}
    return {
        "live": rows[0]["live"],
        "model": next(iter(models), None),
        "passed": len(cases) - len(failures),
        "planning_passed": sum(c["planning_passed"] for c in cases.values()),
        "settlement_outcomes": {
            status: sum(c["settlement_status"] == status for c in cases.values())
            for status in ("skipped", "passed", "failed")
        },
        "total": len(cases),
        "failures": failures,
        "groups": {
            group: {"passed": sum(cases[k]["passed"] for k in keys), "total": len(keys)}
            for group, keys in GROUPS.items()
        },
        "checks": {
            k: {"passed": n - sum(k in failed for failed in failures.values()), "total": n}
            for k, n in sorted(checks.items())
        },
        "latency": _latency(initial),
        "settlement": _latency(settlement),
        "cases": cases,
    }


def compare(before, after):
    # A fully deterministic live path has no observed model name.
    model_used = [
        report["model"]
        for report in (before, after)
        if report["latency"]["calls"] or report["settlement"]["calls"]
    ]
    if (
        before["live"] != after["live"]
        or len(set(model_used)) > 1
        or before["cases"].keys() != after["cases"].keys()
    ):
        raise ValueError("Different model, mode or case set")
    a, b = before["latency"], after["latency"]
    metrics = ("p50_ms", "p95_ms", "max_ms", "total_ms", "calls", "total_tokens")
    return {
        "before_passed": before["passed"],
        "after_passed": after["passed"],
        "fixed": sorted(before["failures"].keys() - after["failures"].keys()),
        "regressions": sorted(after["failures"].keys() - before["failures"].keys()),
        "passed_delta": {
            section: {
                k: after[section][k]["passed"] - v["passed"] for k, v in before[section].items()
            }
            for section in ("groups", "checks")
        },
        "reduction_pct": {
            k: round(100 * (1 - b[k] / a[k]), 2) if a[k] and b[k] is not None else None
            for k in metrics
        },
        "stage_delta_ms": {
            k: round(b["stages"][k]["total_ms"] - v["total_ms"], 2) for k, v in a["stages"].items()
        },
        "repeated_tool_requests_delta": b["repeated_tool_requests"] - a["repeated_tool_requests"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("groups", type=Path, nargs="+")
    cli.add_argument("--baseline", type=Path, help="Previous complete basket score report")
    args = cli.parse_args()
    if args.output.resolve() in {p.resolve() for p in args.groups + [args.baseline] if p}:
        cli.error("Use a separate output path")
    try:
        report = score(args.groups)
        if args.baseline:
            report["comparison"] = compare(json.loads(args.baseline.read_text()), report)
    except (ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Basket tasks passed {report['passed']}/{report['total']}")
    raise SystemExit(int(report["passed"] != report["total"]))
