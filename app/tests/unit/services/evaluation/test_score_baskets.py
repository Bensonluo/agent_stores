import json

import pytest

from app.tests.e2e.basket_eval import CASES, grade, oracle
from app.tests.e2e.score_baskets import compare, score


def _trials():
    rows = []
    for name, task in CASES.items():
        checks = dict.fromkeys(grade(task, {})[0], True)
        checks.update(response=True, read_only=True)
        timings = [
            {
                "phase": "plan",
                "model": "test",
                "turn": 1,
                "ms": 40,
                "prompt_tokens": 9,
                "completion_tokens": 1,
                "tools": ["search_products", "search_products"],
                "repeated_tools": ["search_products"],
                "arguments": "private",
            },
            {"phase": "chat", "turn": 1, "ms": 99},
        ]
        if task.checkout:
            checks["split_settlement"] = True
            timings.extend({"phase": "chat", "turn": t, "ms": 500} for t in range(2, 6))
        totals = oracle(task)
        rows.append(
            {
                "case_id": name,
                "content": "private",
                "live": True,
                "checks": checks,
                "passed": True,
                "ms": 100,
                "error": None,
                "offers": [] if task.gap else [min(totals, key=totals.get)],
                "calls": 1,
                "timings": timings,
            }
        )
    return rows


def _score(tmp_path, rows):
    groups = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, trials in zip(groups, (rows[::2], rows[1::2]), strict=True):
        path.write_text(json.dumps(trials))
    return score(groups)


def test_first_request_clock_and_settlement_are_separate(tmp_path):
    result = _score(tmp_path, _trials())
    assert "private" not in json.dumps(result)
    assert result["passed"] == result["total"] == 12
    first = result["latency"]
    assert (first["count"], first["total_ms"], first["p95_ms"]) == (12, 1200, 100)
    assert (first["calls"], first["total_tokens"], first["repeated_tool_requests"]) == (12, 120, 12)
    assert result["cases"]["exact"]["asgi_ms"] == 99
    assert result["cases"]["penny"]["expected_gap_minor"] == 1
    assert result["checks"]["split_settlement"] == {"passed": 2, "total": 2}
    assert result["settlement"]["count"] == 8
    assert result["settlement"]["total_ms"] == 4000


def test_failures_and_model_comparison(tmp_path):
    rows = _trials()
    rows[0]["checks"]["usable"] = rows[0]["passed"] = False
    rows[0]["ms"] = 200
    before = _score(tmp_path, rows)
    assert before["failures"] == {"exact": ["usable"]}
    assert before["groups"]["composition"] == {"passed": 2, "total": 3}
    assert before["checks"]["usable"] == {"passed": 9, "total": 10}
    result = compare(before, _score(tmp_path, _trials()))
    assert result["fixed"] == ["exact"]
    assert result["passed_delta"]["groups"]["composition"] == 1
    assert result["passed_delta"]["checks"]["usable"] == 1
    assert result["reduction_pct"]["max_ms"] == 50
    for row in rows:
        row.update(live=False, calls=None, timings=[])
    scripted = _score(tmp_path, rows)
    assert scripted["latency"]["total_tokens"] is None
    with pytest.raises(ValueError, match="mode"):
        compare(before, scripted)


def test_distinguish_skipped_settlement_from_failure(tmp_path):
    rows = _trials()
    by_case = {row["case_id"]: row for row in rows}
    skipped = by_case["three_sellers"]
    skipped["checks"]["complete"] = skipped["checks"]["split_settlement"] = skipped["passed"] = (
        False
    )
    skipped["timings"] = skipped["timings"][:2]
    failed = by_case["split"]
    failed["checks"]["split_settlement"] = failed["passed"] = False
    result = _score(tmp_path, rows)
    assert result["settlement_outcomes"] == {"skipped": 1, "passed": 0, "failed": 1}
    assert result["passed"] == 10
    assert result["planning_passed"] == 11


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "mixed", "calls", "checks", "chat"])
def test_reject_incoherent_recordings(tmp_path, invalid):
    rows = _trials()
    if invalid == "missing":
        rows.pop()
    elif invalid == "duplicate":
        rows.append(rows[0])
    elif invalid == "mixed":
        rows[0].update(live=False, calls=None, timings=[])
    elif invalid == "calls":
        rows[0]["calls"] += 1
    elif invalid == "checks":
        rows[0]["checks"]["complete"] = False
    elif invalid == "chat":
        rows[0]["timings"].pop()
    with pytest.raises(ValueError):
        _score(tmp_path, rows)
