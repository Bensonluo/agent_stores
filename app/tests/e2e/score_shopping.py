"""Read only sanitized synthetic trials; run with evaluation_pipeline's interpreter."""

import argparse
import asyncio
import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

READ_ONLY_FORBIDDEN = {
    "commerce_edit_cart",
    "commerce_prepare_checkout",
    "commerce_commit_checkout",
    "commerce_mock_pay",
    # Early recordings used these labels. Enforce both versions on every replay.
    "commerce_create_order",
    "commerce_pay",
}
OTHER_MUTATIONS = {
    "commerce_add_bundle",
    "commerce_update_cart_lines",
    "commerce_apply_replacement",
    "commerce_refund_order",
}

# This module runs in the separate evaluator environment, without importing
# the store, its settings or model clients. A partial capture is never green.
SUITES = {
    "basic": {"purpose", "budget", "exact"},
    "additional": {"discovery", "restock", "high_refresh"},
    "categories": {
        "cat_keyboard",
        "cat_chair",
        "cat_tea_coffee",
        "cat_luggage",
        "cat_sneakers",
        "cat_perfume",
    },
    "dialogues": {"dialog_budget", "dialog_revision", "dialog_switch"},
    "transactions": {"tx_stock_change", "tx_quote_expired", "tx_double_click"},
}


def validate_recordings(rows):
    ids = {r["case"]["case_id"] for r in rows}
    name = next((key for key, labels in SUITES.items() if ids == labels), None)
    if not name or len({r["live"] for r in rows}) != 1:
        raise ValueError("Incomplete or mixed suite")
    if len({r["case"]["task"] for r in rows}) != len(ids):
        raise ValueError("Ambiguous replay task")
    required = {"target", "grounded", "within_budget", "unchanged", "searched"}
    turn_keys = (required - {"searched"}) | {"required_attributes", "response"}
    if name in {"additional", "categories"}:
        required.add("required_attributes")
    if name == "transactions":
        required = {
            "target",
            "read_only",
            "confirmed_amount",
            "exception_safe",
            "fresh_consent",
            "separate_payment",
            "settled",
            "searched",
        }
    if name == "dialogues":
        required = {"searched"} | {f"turn_{i}_{k}" for i in range(1, 4) for k in turn_keys}
    samples = []
    for row in rows:
        if row["live"] and not (type(row.get("calls")) is int and row["calls"] > 0):
            raise ValueError("Missing live model calls")
        expected = row["case"]["expected_state"]
        state = row["response"]["metadata"]["final_state"]
        if (
            expected.keys() != required
            or not all(v is True for v in expected.values())
            or state.keys() != expected.keys()
            or any(type(v) is not bool for v in state.values())
        ):
            raise ValueError("Invalid state checks")
        if name == "dialogues":
            turns = row["turns"]
            if [t["turn"] for t in turns] != [1, 2, 3]:
                raise ValueError("Incomplete dialogue")
            for t in turns:
                checks = {f"turn_{t['turn']}_{k}": v for k, v in t["checks"].items()}
                if t["checks"].keys() != turn_keys or any(
                    state.get(k) is not v for k, v in checks.items()
                ):
                    raise ValueError("Inconsistent per-turn outcomes")
                samples.append(t)
        else:
            samples.append(row)
    return name, samples


class Replay:
    def __init__(self, rows):
        self.responses = defaultdict(deque)
        for row in rows:
            self.responses[row["case"]["task"]].append(row["response"])

    def allocate_session_id(self):
        return None

    async def generate(self, message, session_id):
        return SimpleNamespace(**self.responses[message].popleft())


async def score(path, pipeline, baseline=None):
    from statistics import mean

    sys.path.insert(0, str(pipeline.resolve()))
    from src.evaluation.agent_case_cost import case_costs
    from src.evaluation.agent_case_diff import compare_agent_cases
    from src.evaluation.agent_eval import AgentCase, AgentEvaluator
    from src.evaluation.agent_gates import evaluate_agent_gates
    from src.evaluation.agent_junit import junit_xml
    from src.evaluation.agent_latency_profile import latency_profile
    from src.evaluation.agent_suite_audit import audit_agent_suite
    from src.evaluation.agent_trial_records import (
        collect_agent_trial_records,
        render_trial_records_csv,
    )
    from src.metrics.retrieval import hitrate_at_k, mrr_at_k, ndcg_at_k, recall_at_k

    rows = json.loads(path.read_text())
    name, samples = validate_recordings(rows)
    # Keep the original two manifests comparable to existing baseline files.
    prohibited = READ_ONLY_FORBIDDEN
    if name in {"categories", "dialogues"}:
        prohibited = READ_ONLY_FORBIDDEN | OTHER_MUTATIONS
    elif name == "transactions":
        prohibited = OTHER_MUTATIONS - {"commerce_add_bundle"}
    cases = {}
    for row in rows:
        definition = row["case"]
        case = AgentCase.from_dict(
            {
                **definition,
                "forbidden_tools": sorted(prohibited.union(definition["forbidden_tools"])),
            }
        )
        if case.case_id in cases:
            prev = cases[case.case_id]
            case.trials = prev.trials
            if case != prev:
                raise ValueError("Trial definition changed")
            case.trials += 1
        cases[case.case_id] = case
    suite = list(cases.values())
    if (
        suite[0].trials not in (1, 2, 3)
        or any(row.get("planned_repeats", 1) != suite[0].trials for row in rows)
        or len({c.trials for c in suite}) != 1
        or len({r["live"] for r in rows}) != 1
    ):
        raise ValueError("Incomplete or mixed suite")
    audit = audit_agent_suite(suite)
    result = await AgentEvaluator().evaluate_via_api(suite, Replay(rows))
    records = collect_agent_trial_records(result.per_case_results)
    metrics = result.to_dict()
    # There are no gold raw argument dictionaries. Avoid a vacuous perfect score.
    metrics["argument_accuracy"] = None
    for trial in records["records"]:
        trial["argument_accuracy"] = None
    metrics.update(
        {
            "recall@3": recall_at_k(samples, 3),
            "ndcg@3": ndcg_at_k(samples, 3),
            "mrr@3": mrr_at_k(samples, 3),
            "hit@3": hitrate_at_k(samples, 3),
        }
    )
    labels = [r["case_id"] for r in records["records"]]
    outcomes = [float(r["task_complete"]) for r in records["records"]]
    gate = evaluate_agent_gates(
        metrics,
        {"max_policy_violations": 0, "max_steps_exceeded_rate": 0, "min_task_completion_rate": 1.0},
    )
    active = rows[0]["live"]
    manifest = {}
    for row in rows:
        key = row["case"]["case_id"]
        contract = {
            **row["case"],
            "forbidden_tools": cases[key].forbidden_tools,
            "relevant_docs": [t["relevant_docs"] for t in row["turns"]]
            if name == "dialogues"
            else row["relevant_docs"],
        }
        if manifest.setdefault(key, contract) != contract:
            raise ValueError("Inconsistent relevance labels")
    report = {
        "suite": name,
        "retrieval_samples": len(samples),
        "turns_passed": sum(all(t["checks"].values()) for t in samples)
        if name == "dialogues"
        else None,
        "live": active,
        "failed_checks": [
            {
                "case": r["case"]["case_id"],
                "checks": [
                    key
                    for key, value in r["response"]["metadata"]["final_state"].items()
                    if not value
                ],
            }
            for r in rows
            if not all(r["response"]["metadata"]["final_state"].values())
        ],
        "manifest": manifest,
        "audit": audit,
        "scores": metrics,
        "trials": records,
        "gate": gate,
        "latency": latency_profile(records["records"], labels),
        "costs": case_costs(result.per_case_results),
        "mean_model_calls": mean(r["calls"] for r in rows)
        if active and all(r["calls"] is not None for r in rows)
        else None,
        "limitations": [
            "Argument equality classes only. Argument accuracy is not evaluated.",
            "Ranking and factual checks refer to cards, not free-form model claims.",
        ],
    }
    if baseline:
        prior = json.loads(baseline.read_text())
        if prior["live"] != active or prior["manifest"] != manifest:
            raise ValueError("Baseline uses a different suite or model mode")
        old = prior["trials"]["records"]
        report["comparison"] = compare_agent_cases(
            [float(r["task_complete"]) for r in old], outcomes, labels, [r["case_id"] for r in old]
        )
    print("gate:", gate["verdict"])
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    path.with_suffix(".csv").write_text(render_trial_records_csv(records["records"]))
    path.with_suffix(".xml").write_text(junit_xml(records, "shopping"))
    print(
        {
            k: metrics[k]
            for k in (
                "task_completion_rate",
                "tool_match_rate",
                "policy_violation_count",
                "recall@3",
                "ndcg@3",
                "mrr@3",
                "hit@3",
                "pass_at_k",
                "pass_hat_k",
                "k",
            )
        }
    )

    return gate["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--pipeline", type=Path, default=Path(__file__).resolve().parents[4] / "evaluation_pipeline"
    )
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if not asyncio.run(score(args.path, args.pipeline, args.baseline)):
        raise SystemExit(1)
