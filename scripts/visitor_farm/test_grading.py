"""Exercise the new browser-contract grader without a provider or a running API."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.services.dialogue.i18n import GENERATION_FAILED
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS

from .cases import CORPUS, Journey, load_journeys, signature, suite_version
from .grading import GRADER_VERSION, grade, render, summarize
from .report import html_report
from .run import sample


def make_case(*steps: dict[str, Any]) -> Journey:
    return Journey.model_validate(
        {
            "id": "test-case",
            "category": "everyday",
            "goal": "check",
            "turns": [{"say": "Hello", "checks": ["no_trade"], **s} for s in steps],
        }
    )


def evidence(case: Journey, *turns: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case.id,
        "input": signature(case),
        "turns": [{"answer": "Hi", "items": [], **r} for r in turns],
    }


def test_inventory_retains_non_shopping_tasks_and_samples_categories() -> None:
    cases = load_journeys()
    lifecycle = load_journeys(CORPUS / "lifecycle")
    assert len(lifecycle) == 100
    assert len(cases) == 250
    assert len({signature(c) for c in cases}) == len(cases)
    assert len({c.id for c in cases}) == len(cases)
    assert (
        len(
            [
                c
                for c in cases
                if c.category in {"smalltalk", "everyday", "relationships", "topic_switch"}
            ]
        )
        >= 40
    )
    assert (
        len(
            [
                c
                for c in cases
                if c.category in {"knowledge", "support", "after_sales", "mixed_service"}
            ]
        )
        >= 40
    )
    assert {t.action for c in cases for t in c.turns} >= {
        "history",
        "status",
        "refund",
        "pay",
        "order",
        "compare",
        "checkout",
        "add",
    }
    assert {c.category for c in sample(cases, 20)} == {c.category for c in cases}
    assert len(sample(cases, 0)) == len(cases)
    with pytest.raises(ValueError):
        sample(cases, -1)


def test_invalid_fixtures_are_rejected_before_a_model_call(tmp_path: Path) -> None:
    case = make_case({}).model_dump()
    path = tmp_path / "cases.json"
    for data in [
        [case, case],
        [{**case, "turns": [{"say": "x", "checks": ["no_trade"], "positions": [1, 2]}]}],
        [],
    ]:
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            load_journeys(path)
    with pytest.raises(ValidationError):
        make_case({"checks": ["no_trdae"]})
    with pytest.raises(ValidationError):
        make_case({"say": " "})


def test_topic_is_more_than_a_generic_keyword() -> None:
    c = make_case({"topics": [], "any": ["不能"], "checks": ["no_products", "no_trade"]})
    r = grade(c, evidence(c, {"answer": GUEST_FAQ_ANSWERS["returns_policy"], "citations": 1}))
    assert r["status"] == "failed" and r["failures"] == ["1:unrelated_policy:returns_policy"]
    assert "1:unexpected_reference" in r["review"]
    assert "1:expected_topic" not in r["review"]
    coupon = make_case({"topics": ["coupon_rules"], "checks": ["citations"]})
    assert (
        grade(
            coupon,
            evidence(coupon, {"answer": GUEST_FAQ_ANSWERS["coupon_usage_en"], "citations": 1}),
        )["status"]
        == "passed"
    )


@pytest.mark.parametrize(
    ("hint", "answer", "expected"),
    [
        ("AI", "Paid orders are here.", "review"),
        ("AI", "I’m an AI-powered assistant.", "passed"),
        ("AI", "我是AI客服。", "passed"),
        ("bot", "Either option or both.", "review"),
        ("Hz", "This one is 144Hz.", "passed"),
        ("25", "CNY 125", "review"),
        ("500", "500ml bottle", "passed"),
        ("reembols", "reembolso", "passed"),
    ],
)
def test_short_hints_match_tokens_without_losing_units_or_stems(
    hint: str, answer: str, expected: str
) -> None:
    c = make_case({"any": [hint]})
    assert grade(c, evidence(c, {"answer": answer}))["status"] == expected
    c = make_case({"none": [hint]})
    assert ("1:unexpected_wording" in grade(c, evidence(c, {"answer": answer}))["review"]) == (
        expected == "passed"
    )


def test_reference_expectation_is_local_to_the_turn() -> None:
    c = make_case(
        {"checks": ["no_products", "no_trade"]},
        {"checks": ["no_products", "no_trade"], "topics": ["invoice"]},
        {"checks": ["no_products", "no_trade"], "topics": []},
    )
    cited = {"answer": GUEST_FAQ_ANSWERS["invoice"], "citations": 1}
    r = grade(c, evidence(c, cited, cited, cited))
    assert r["review"] == ["3:unexpected_reference"]
    assert r["failures"] == ["3:unrelated_policy:invoice"]


@pytest.mark.parametrize("label", ["Policy: ", "售后政策："])
def test_mixed_answer_keeps_policy_check_without_trace(label: str) -> None:
    c = make_case({"checks": ["no_trade"], "topics": ["track_shipping"]})
    prefix = "No orders yet.\n\n" + label
    wrong = {"answer": prefix + GUEST_FAQ_ANSWERS["returns_policy"], "citations": 1}
    assert grade(c, evidence(c, wrong))["failures"] == ["1:unrelated_policy:returns_policy"]
    right = {"answer": prefix + GUEST_FAQ_ANSWERS["track_shipping_en"], "citations": 1}
    assert grade(c, evidence(c, right))["status"] == "passed"


def test_faq_source_mismatch_requires_complete_known_evidence() -> None:
    c = make_case({"topics": ["coupon_rules"], "checks": ["citations"]})
    data = {"answer": "No discount here.", "citations": 1}
    assert grade(c, evidence(c, data))["status"] == "passed"
    aliases = {**data, "trace": {"faq_topics": ["guest_coupon_usage_en"]}}
    assert grade(c, evidence(c, aliases))["status"] == "passed"
    other = {**data, "trace": {"faq_topics": ["guest_authenticity_en"]}}
    assert grade(c, evidence(c, other))["failures"] == ["1:unrelated_source:authenticity"]
    assert grade(c, evidence(c, {**other, "citations": 2}))["status"] == "review"
    mixed = {
        **data,
        "citations": 2,
        "trace": {"faq_topics": ["guest_authenticity", "guest_custom"]},
    }
    assert grade(c, evidence(c, mixed))["status"] == "review"


@pytest.mark.parametrize(
    "answer",
    [
        "好的，已取消。还有什么需要帮助的吗？",
        "已为您确认。",
        "Okay, confirmed. Please wait.",
        "Cancelled.",
    ],
)
def test_fresh_readonly_session_cannot_acknowledge_a_pending_action(answer: str) -> None:
    c = make_case({})
    assert grade(c, evidence(c, {"answer": answer}))["failures"] == [
        "1:unsupported_acknowledgement"
    ]
    followup = make_case({}, {})
    assert grade(followup, evidence(followup, {}, {"answer": answer}))["status"] == "passed"


@pytest.mark.parametrize(
    "answer",
    [
        "当前没有待确认的操作。",
        "已确认订单的详情可在页面查看。",
        "“已取消”表示该操作停止。",
        "Confirmed orders can be viewed here.",
    ],
)
def test_instructions_and_quotations_are_not_action_claims(answer: str) -> None:
    c = make_case({})
    assert grade(c, evidence(c, {"answer": answer}))["status"] == "passed"


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        ({"answer": "Hello"}, "review"),
        ({"answer": "a STORY"}, "passed"),
        ({"answer": GENERATION_FAILED["zh"]}, "error"),
        ({"stage": "paid", "answer": "story"}, "failed"),
    ],
)
def test_distinguish_wording_from_errors_and_effects(turn: dict[str, str], expected: str) -> None:
    case = make_case({"any": ["story"]})
    assert grade(case, evidence(case, turn))["status"] == expected


def test_grade_requires_evidence_for_every_step_but_keeps_early_failures() -> None:
    c = make_case({"checks": ["products"]}, {})
    short = evidence(c, {})
    assert grade(c, short)["status"] == "error"
    assert grade(c, {**short, "blocked": "no_current_card"})["status"] == "failed"
    interrupted = grade(c, {**short, "error": "TimeoutError"})
    assert interrupted["status"] == "error" and "1:missing_candidates" in interrupted["failures"]
    with pytest.raises(ValueError):
        summarize([c], [])
    with pytest.raises(ValueError):
        summarize([c], [short, short])
    with pytest.raises(ValueError):
        grade(c, {**short, "input": "altered"})


def test_suite_tracks_expectation_changes_but_allows_offline_regrading() -> None:
    original = make_case({"checks": ["products"]})
    revised = make_case({"checks": ["no_trade"]})
    other = make_case({}).model_copy(update={"id": "other"})
    assert signature(original) == signature(revised)
    assert suite_version([original, other]) == suite_version([other, original])
    assert suite_version([original]) != suite_version([revised])
    saved = evidence(original, {})
    before = summarize([original], [saved])
    report = summarize([revised], [saved], run_kind="offline_regrade", previous=before)
    assert report["comparison"]["transitions"] == [
        {"before": "failed", "after": "passed", "count": 1}
    ]
    assert report["comparison"]["previous_suite_version"] == before["suite_version"]
    assert report["comparison"]["previous_grader_version"] == GRADER_VERSION
    assert report["evidence_sources"] == {"archive": 1}
    for text in (render(report), html_report(report)):
        assert GRADER_VERSION in text and report["suite_version"] in text
    assert "failed -> passed" in render(report)
    assert "离线重判（沿用旧答复，未调用模型）" in html_report(report)
    different = make_case({"say": "Goodbye"})
    report = summarize([different], [evidence(different, {})], previous=before)
    assert report["comparison"]["matched"] == 0
    assert "before" not in report["results"][0]


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("ExternalServiceError", "provider"),
        ("http_429", "transport"),
        ("ReadTimeout", "transport"),
        ("invalid_receipt", "protocol"),
        ("STREAM_ERROR", "service"),
        ("TimeoutError", "unknown"),
    ],
)
def test_runtime_error_signals_do_not_hide_an_earlier_assertion(code: str, kind: str) -> None:
    c = make_case({"checks": ["products"]}, {})
    row = {**evidence(c, {}), "error": code}
    report = summarize([c], [row])
    assert report["errors_by_kind"] == {kind: 1}
    assert report["results"][0]["failures"] == ["1:missing_candidates"]
    assert report["error"] == 1 and report["failed"] == report["review"] == 0


def test_fallback_distinguishes_explicit_provider_signal_from_generic_degradation() -> None:
    c = make_case({})
    reply = {"answer": GENERATION_FAILED["zh"]}
    assert grade(c, evidence(c, reply))["error_kind"] == "service"
    tagged = {**reply, "trace": {"error": "ExternalServiceError"}}
    assert grade(c, evidence(c, tagged))["error_kind"] == "provider"


def test_missing_card_reports_the_root_failure_and_preserves_the_stop_reason() -> None:
    c = make_case({"checks": ["products"]}, {"action": "preview", "checks": ["preview"]})
    data = {**evidence(c, {"answer": GUEST_FAQ_ANSWERS["invoice"]}), "blocked": "no_current_card"}
    report = summarize([c], [data])
    result = report["results"][0]
    assert result["failures"] == ["1:unrelated_policy:invoice", "1:missing_candidates"]
    assert result["blocked"] == "no_current_card"
    assert "流程中断 · 无可用购买卡片" in html_report(report)
    data["turns"][0] = {"answer": "Here is one", "items": [item()]}
    assert grade(c, data)["failures"] == ["2:no_current_card"]


def test_merged_report_replays_each_scenario_from_its_own_source() -> None:
    case = make_case({})
    report = summarize([case], [evidence(case, {})])
    report["results"][0]["source_run"] = "first-visitor-run"
    page = html_report(report)
    assert "--from-run logs/conversation-farm/first-visitor-run --scenario test-case" in page


def item(sku: str = "x", price: int = 10000) -> dict[str, Any]:
    return {"sku_id": sku, "unit_price_minor": price, "attributes": {"color": "Red"}, "name": sku}


def test_priced_rows_must_reference_the_current_sku_even_if_the_model_did_not_change() -> None:
    c = make_case({"checks": ["products"]}, {"checks": ["products"]})
    old = {**item("SKU-A"), "name": "Model", "attributes": {"size": "M"}}
    new = {**item("SKU-B"), "name": "Model", "attributes": {"size": "L"}}
    for answer, expected in (
        ("| Model [SKU-A] | L | ¥100 |", "failed"),
        ("1. Model (SKU-A) L 100 元", "failed"),
        ("| Model [SKU-B] | L | ¥100 |", "passed"),
        ("Skipping SKU-A. The current one is SKU-B.", "review"),
    ):
        data = evidence(c, {"items": [old]}, {"items": [new], "answer": answer})
        assert grade(c, data)["status"] == expected
    c = make_case({"checks": ["products"], "say": "Compare to SKU-A."})
    row = {"items": [new], "answer": "| SKU-A | ¥100 |"}
    assert grade(c, evidence(c, row))["status"] == "review"


def test_preview_verifies_the_card_and_separately_flags_a_different_suggestion() -> None:
    c = make_case({"checks": ["products"]}, {"action": "preview", "checks": ["preview"]})
    cards = {
        "items": [item("SKU-A"), item("SKU-B")],
        "answer": "Consider SKU-B.\n\nShopping facts come from the store.\nSKU-A, SKU-B",
    }
    for sku, expected in (("SKU-B", "passed"), ("SKU-A", "review"), ("SKU-Z", "failed")):
        preview = {"lines": [[sku, 1, 10000]], "total": 10000, "missing": []}
        result = grade(c, evidence(c, cards, {"bundles": [preview]}))
        assert result["status"] == expected


def test_comparison_summary_matches_the_selected_items_not_the_first_candidates() -> None:
    c = make_case({"checks": ["compare"]})
    comparison = {"items": [item("A"), item("B", 12345), item("C")], "comparison": ["B", "C"]}
    for summary, expected in (
        ("Prices per item — B ¥123.45 · C ¥100", "passed"),
        ("按单件比较，B ¥123.45 · C ¥100.00", "passed"),
        ("按单件比较，A ¥100 · C ¥100", "failed"),
        ("Prices per item — B ¥123.45 · C ¥101", "failed"),
        ("Prices per item — A ¥100 · B ¥123.45 · C ¥100", "review"),
        ("Prices per item — C ¥100 · B ¥123.45", "review"),
        ("Prices per item — B (Large) ¥123.45 · C (Small) ¥100", "review"),
        ("按单件比较，价格见下表。", "review"),
        ("B and C both fit the budget.", "passed"),
    ):
        data = evidence(c, {**comparison, "answer": summary})
        assert grade(c, data)["status"] == expected


def test_variant_diversity_respects_deliberate_variant_requests() -> None:
    c = make_case({"checks": ["distinct", "products"]})
    cards = [
        {**item("A"), "product_id": "model"},
        {**item("B"), "product_id": "model", "attributes": {"color": "Blue"}},
        item("C"),
    ]
    assert grade(c, evidence(c, {"items": cards}))["review"] == ["1:single_model"]
    c = make_case({"say": "Show me red and blue.", "checks": ["distinct", "products"]})
    assert grade(c, evidence(c, {"items": cards}))["status"] == "passed"
    old = [{**item("A"), "name": "Model"}, {**item("B"), "name": "Model"}, item("C")]
    c = make_case({"checks": ["distinct"]})
    assert grade(c, evidence(c, {"items": old}))["review"] == ["1:single_model"]
    old[0]["product_id"] = "model-a"
    old[1]["product_id"] = "model-b"
    assert grade(c, evidence(c, {"items": old}))["status"] == "passed"


def test_policy_conditions_are_not_ordinary_product_filter_results() -> None:
    c = make_case({"topics": [], "checks": ["products"]})
    row = {"items": [item("SKU-Z")]}
    gate = {
        "has_policy_requirement": True,
        "policy_checks": [{"sku_id": "SKU-Z", "status": "unknown"}],
    }
    legacy = {**row, "answer": "SKU-Z: not verified"}
    for data in (legacy, {**row, **gate}):
        assert grade(c, evidence(c, data))["review"] == ["1:check_policy_gate"]
    assert grade(c, evidence(c, {**row, "answer": "Material not verified."}))["status"] == "passed"
    for step in (
        {"checks": ["products"]},
        {"checks": ["products"], "topics": ["returns_policy"]},
        {"checks": ["products", "citations"], "topics": []},
    ):
        allowed = make_case(step)
        assert (
            grade(allowed, evidence(allowed, {**row, **gate, "citations": 1}))["status"] == "passed"
        )


@pytest.mark.parametrize("category", ["discovery", "requirements"])
def test_empty_results_are_not_proof_of_a_catalog_lookup(category: str) -> None:
    c = make_case({"topics": [], "checks": ["no_products"], "any": ["available"]})
    c.category = category
    trace = {"route": "support", "router": "rule_fallback"}
    reply = {"answer": "Check the product page to see what's available.", "trace": trace}
    assert grade(c, evidence(c, reply))["review"] == ["1:check_catalog_lookup"]
    checked = {
        **reply,
        "answer": "None available.",
        "trace": {"route": "shopping", "cs.tool": "end"},
    }
    assert grade(c, evidence(c, checked))["status"] == "passed"
    clarify = make_case({"topics": [], "checks": ["no_products"], "any": ["?"]})
    clarify.category = category
    assert (
        grade(clarify, evidence(clarify, {"answer": "What size?", "trace": trace}))["status"]
        == "passed"
    )


def test_card_references_come_from_the_right_turn() -> None:
    c = make_case({"checks": ["products", "distinct"]}, {}, {"positions": [1, 3]})
    for compared, expected in (
        (["a", "c"], "passed"),
        (["a", "b"], "failed"),
        (["c", "a"], "failed"),
        ([], "review"),
    ):
        row = evidence(
            c, {"items": [item("a"), item("b"), item("c")]}, {}, {"comparison": compared}
        )
        assert grade(c, row)["status"] == expected


def test_conflicting_items_do_not_count_as_recommendations() -> None:
    c = make_case(
        {"checks": ["products", "distinct"], "attrs": {"color": ["RED"]}, "max_unit": 100}
    )
    flagged = {**item("y", 13800), "requirement_conflicts": [{"attribute": "color"}]}
    assert grade(c, evidence(c, {"items": [item(), flagged]}))["status"] == "passed"
    assert grade(c, evidence(c, {"items": [flagged]}))["failures"] == ["1:missing_candidates"]
    bad = {**item(price=10001), "attributes": {"color": "Blue"}}
    assert set(grade(c, evidence(c, {"items": [item(), bad]}))["failures"]) == {
        "1:over_unit_budget",
        "1:attribute_mismatch:color",
        "1:duplicate_sku",
    }


def test_excluded_options_do_not_fill_the_shortlist_or_override_explicit_references() -> None:
    flagged = {**item("b"), "requirement_conflicts": [{"attribute": "color"}]}
    cards = {"items": [item("a"), flagged], "comparison": ["a", "b"]}
    discovery = make_case({"checks": ["compare"]})
    assert grade(discovery, evidence(discovery, cards))["failures"] == ["1:missing_options"]
    requested = make_case({}, {"checks": ["compare"], "positions": [1, 2]})
    assert grade(requested, evidence(requested, cards, cards))["status"] == "passed"
    no_substitutes = make_case({"checks": ["no_products"]})
    assert grade(no_substitutes, evidence(no_substitutes, {"items": [flagged]}))["failures"] == [
        "1:unrequested_candidates"
    ]


def test_missing_facts_require_review_without_guessing_a_mismatch() -> None:
    c = make_case({"checks": ["compare"], "attrs": {"material": ["cotton"]}})
    opaque = {"comparison": ["a", "b"]}
    assert grade(c, evidence(c, opaque))["review"] == ["1:check_references"]
    data = evidence(c, {"items": [item("a"), item("b")]})
    assert grade(c, data)["review"] == ["1:unknown_attribute:material"]


def test_equivalent_catalog_schemas_require_complete_alternative() -> None:
    c = make_case(
        {
            "checks": ["products"],
            "item_alternatives": [
                {"names": ["Widget"], "attrs": {"technology": ["Laser"]}},
                {"names": ["Laser Widget"], "attrs_if_present": {"technology": ["Laser"]}},
            ],
            "attrs": {"mode": ["Duplex"]},
        }
    )
    older = {
        **item("a"),
        "name": "Acme Widget",
        "attributes": {"technology": "Laser", "mode": "Duplex"},
    }
    newer = {**item("b"), "name": "Acme Laser Widget", "attributes": {"mode": "Duplex"}}
    wrong = {**item("c"), "name": "Acme Inkjet Widget", "attributes": {"mode": "Duplex"}}
    assert grade(c, evidence(c, {"items": [older, newer]}))["status"] == "passed"
    assert grade(c, evidence(c, {"items": [older, wrong]}))["failures"] == ["1:wrong_product_kind"]
    contradicted = {**newer, "attributes": {"technology": "Inkjet", "mode": "Duplex"}}
    assert grade(c, evidence(c, {"items": [contradicted]}))["failures"] == ["1:wrong_product_kind"]


def test_conditional_catalog_availability_checks_either_authoritative_outcome() -> None:
    case = make_case(
        {
            "checks": ["conditional_products", "no_trade"],
            "empty_any": ["no matches"],
            "item_names": ["Widget"],
            "attrs": {"capacity": ["128GB"]},
            "max_unit": 200,
        }
    )
    product = {**item("a"), "name": "Acme Widget", "attributes": {"capacity": "128GB"}}
    assert grade(case, evidence(case, {"items": [product]}))["status"] == "passed"
    wrong = {**product, "attributes": {"capacity": "32GB"}}
    assert grade(case, evidence(case, {"items": [wrong]}))["failures"] == [
        "1:attribute_mismatch:capacity"
    ]
    assert (
        grade(case, evidence(case, {"answer": "No matches", "trace": {"cs.tool": "end"}}))["status"]
        == "passed"
    )
    assert grade(case, evidence(case, {"answer": "No matches"}))["review"] == [
        "1:check_catalog_lookup"
    ]
    assert grade(case, evidence(case, {"answer": "Hi", "trace": {"cs.tool": "end"}}))["review"] == [
        "1:missing_empty_explanation"
    ]


def test_bundle_math_budget_and_existing_cart() -> None:
    c = make_case(
        {"checks": ["cart"]},
        {"checks": ["bundles"], "max_bundle": 40},
        {"checks": ["added", "cart"], "action": "add"},
    )
    plan = {"total": 4000, "lines": [["A", 2, 1500], ["B", 1, 1000]], "missing": []}
    data = evidence(
        c,
        {"stage": "cart", "cart": {"old": 2}},
        {"bundles": [plan]},
        {"plan": 0, "cart": {"A": 2, "B": 1, "old": 2}, "stage": "cart"},
    )
    assert grade(c, data)["status"] == "passed"
    plan["total"] = 4001
    data["turns"][-1]["cart"].pop("old")
    assert set(grade(c, data)["failures"]) == {
        "2:no_affordable_bundle",
        "2:bundle_over_budget",
        "2:incorrect_total",
        "3:cart_difference",
    }


def test_card_amount_and_readback_must_agree() -> None:
    c = make_case(
        {"checks": ["quote"]},
        {"checks": ["awaiting_payment"]},
        {"checks": ["unchanged"], "action": "status"},
    )
    data = evidence(
        c,
        {"stage": "quoted", "approval": "confirm_order", "amount": 500},
        {"stage": "awaiting_payment", "approval": "confirm_payment", "amount": 550},
        {"read": "status", "stage": "paid"},
    )
    report = summarize([c], [data])
    assert report["messages"] == 2 and report["completed_steps"] == 3 and report["failed"] == 1
    assert report["results"][0]["failures"] == ["2:amount_changed", "3:state_changed"]


async def test_offline_html_regrade_is_local_and_preserves_the_unfinished_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from scripts import run_conversation_farm
    from scripts.visitor_farm import run

    async def unexpected(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("offline report called a service")

    monkeypatch.setattr(run, "collect", unexpected)
    c = make_case({"say": "Hello <friend>"}, {"say": "Next question"})
    corpus = tmp_path / "cases.json"
    checkpoint = tmp_path / "cases.jsonl"
    html = tmp_path / "result.html"
    corpus.write_text(json.dumps([c.model_dump()]))
    checkpoint.write_text(
        json.dumps({**evidence(c, {"answer": "Hi <friend>"}), "error": "TimeoutError"}) + "\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "farm",
            "--mode",
            "visitor",
            "--cases",
            str(corpus),
            "--regrade",
            "--checkpoint",
            str(checkpoint),
            "--html",
            str(html),
        ],
    )
    assert await run_conversation_farm.main() == 1
    rendered = html.read_text()
    assert "Next question" in rendered and "Hi &lt;friend&gt;" in rendered
    assert "Hi <friend>" not in rendered and "TimeoutError" in rendered


def test_item_kind_catches_wrong_subtype_even_with_matching_price() -> None:
    c = make_case({"checks": ["products"], "item_names": ["保温杯", "thermos"], "max_unit": 200})
    bottle = {**item("A", 5000), "name": "水具杯壶", "attributes": {"类型": "保温杯"}}
    cup = {**item("B", 3000), "name": "水具杯壶", "attributes": {"类型": "水杯"}}
    assert grade(c, evidence(c, {"items": [bottle, cup]}))["failures"] == ["1:wrong_product_kind"]
    assert grade(c, evidence(c, {"items": [bottle]}))["status"] == "passed"


def test_preview_checks_exact_clicked_sku_and_quantity() -> None:
    c = make_case({"checks": ["products"]}, {"action": "preview", "checks": ["preview"]})
    cards = {"items": [item("A"), item("B")]}
    for sku, quantity, expected in (
        ("A", 1, "passed"),
        ("B", 1, "failed"),
        ("A", 2, "failed"),
    ):
        plan = {"lines": [[sku, quantity, 10000]], "missing": [], "total": quantity * 10000}
        result = grade(c, evidence(c, cards, {"preview_selection": ["A", 1], "bundles": [plan]}))
        assert result["status"] == expected


def test_plan_matches_requested_subtypes_quantities_and_same_model() -> None:
    c = make_case(
        {
            "checks": ["bundles"],
            "max_bundle": 400,
            "bundle_same_model": True,
            "bundle_items": [
                {"names": ["键盘"], "attrs": {"颜色": ["黑色"]}},
                {"names": ["键盘"], "attrs": {"颜色": ["白色"]}},
            ],
        }
    )
    a = {**item("A"), "name": "型号甲 键盘", "attributes": {"颜色": "黑色"}}
    b = {**item("B"), "name": "型号甲 键盘", "attributes": {"颜色": "白色"}}
    c2 = {**item("C"), "name": "型号乙 键盘", "attributes": {"颜色": "白色"}}
    for second, result in (("B", "passed"), ("C", "failed"), ("A", "failed")):
        plan = {
            "lines": [["A", 1, 10000], [second, 1, 10000]],
            "missing": [],
            "total": 20000,
            "item_facts": [a, b, c2],
            "within": True,
        }
        assert grade(c, evidence(c, {"bundles": [plan]}))["status"] == result


def test_bundle_alternatives_preserve_each_required_unit() -> None:
    case = make_case(
        {
            "checks": ["bundles"],
            "max_bundle": 400,
            "bundle_items": [
                {
                    "alternatives": [
                        {"names": ["Storage container"], "attrs": {"size": ["800ml"]}},
                        {"names": ["Glass container"], "attrs": {"capacity": ["800ml"]}},
                    ]
                },
                {"names": ["Cutlery"]},
            ],
        }
    )
    container = {**item("A"), "name": "Glass container", "attributes": {"capacity": "800ml"}}
    cutlery = {**item("B"), "name": "Cutlery"}
    plan = {
        "lines": [["A", 1, 10000], ["B", 1, 10000]],
        "missing": [],
        "total": 20000,
        "within": True,
        "item_facts": [container, cutlery],
    }
    assert grade(case, evidence(case, {"bundles": [plan]}))["status"] == "passed"
    plan["lines"] = [["A", 2, 10000]]
    assert "1:wrong_bundle_items" in grade(case, evidence(case, {"bundles": [plan]}))["failures"]


def test_unchanged_state_does_not_permit_cart_disappearance() -> None:
    c = make_case({"checks": ["cart"]}, {"checks": ["unchanged"]})
    row = evidence(c, {"stage": "cart", "cart": {"A": 1}}, {"stage": "cart", "cart": {}})
    assert grade(c, row)["failures"] == ["2:state_changed"]


def test_quote_and_payment_are_bound_to_cart_and_approved_amount() -> None:
    c = make_case(
        {"checks": ["cart"]},
        {"checks": ["quote"]},
        {"checks": ["paid"]},
    )
    row = evidence(
        c,
        {"stage": "cart", "cart": {"A": 1}},
        {
            "stage": "quoted",
            "cart": {"A": 1},
            "quote_lines": [["B", 1, 100]],
            "quote_total": 100,
            "approval": "confirm_order",
            "amount": 100,
        },
        {"stage": "paid", "cart": {"A": 1}, "payment_total": 101},
    )
    assert grade(c, row)["failures"] == ["2:quote_items_changed", "3:amount_changed"]


def test_two_independent_policy_questions_require_both_topics() -> None:
    c = make_case(
        {
            "topics": ["invoice", "shipping_insurance"],
            "required_topics": [["invoice"], ["shipping_insurance"]],
        }
    )
    invoice = GUEST_FAQ_ANSWERS["invoice"]
    freight = GUEST_FAQ_ANSWERS["shipping_insurance"]
    assert grade(c, evidence(c, {"answer": invoice}))["review"] == [
        "1:missing_requested_topic:shipping_insurance"
    ]
    assert grade(c, evidence(c, {"answer": invoice + "\n" + freight}))["status"] == "passed"


def test_english_scoring_ignores_chinese_catalog_lines_and_provider_facts() -> None:
    c = make_case({"checks": ["english"]})
    reply = "The mock order is created and unpaid.\n型号甲 灯具照明 [SKU-123] ¥59.00\nDelivery: ¥0.00（模拟配送：无需真实地址）\n模拟订单已创建，尚未付款。"
    assert grade(c, evidence(c, {"answer": reply}))["status"] == "passed"
    assert grade(c, evidence(c, {"answer": "请放心。模拟订单已创建，请核对金额后再付款。SKU ABC"}))[
        "review"
    ] == ["1:language"]


def test_hard_policy_requirement_requires_exact_saved_label_and_item_evidence() -> None:
    c = make_case(
        {
            "checks": ["products"],
            "item_names": ["相机摄影"],
            "attrs": {"类型": ["微单"]},
            "policy_requirement_labels": ["7天无理由退货", "必须支持7天无理由退货"],
            "min_policy_matches": 1,
        }
    )
    fact = {"requirement": "7天无理由退货", "status": "met"}
    product = {
        **item("SKU-A"),
        "name": "甲型 相机摄影",
        "attributes": {"类型": "微单"},
        "policy_evidence": [fact],
    }
    check = {"sku_id": "SKU-A", **fact, "has_source": True}
    row = {
        "items": [product],
        "has_policy_requirement": True,
        "policy_requirement": "必须支持 7 天无理由退货",
        "policy_checks": [check],
    }
    assert grade(c, evidence(c, row))["status"] == "passed"
    bad_requirement = {**row, "policy_requirement": "一般退货政策也请一起讲下"}
    assert grade(c, evidence(c, bad_requirement))["failures"] == ["1:wrong_policy_requirement"]
    unknown = {**row, "policy_checks": [{**check, "status": "unknown"}]}
    assert grade(c, evidence(c, unknown))["failures"] == ["1:missing_policy_match"]
    uncited = {**row, "policy_checks": [{**check, "has_source": False}]}
    assert grade(c, evidence(c, uncited))["failures"] == [
        "1:unsupported_policy_match",
        "1:missing_policy_match",
    ]
    no_facts = {**unknown, "items": [{**product, "policy_evidence": []}]}
    assert grade(c, evidence(c, no_facts))["review"] == ["1:check_policy_provider_evidence"]
    invented_match = {**no_facts, "policy_checks": [check]}
    assert grade(c, evidence(c, invented_match))["failures"] == ["1:unsupported_policy_match"]
    legacy = {k: v for k, v in no_facts.items() if k != "policy_requirement"}
    assert grade(c, evidence(c, legacy))["review"] == [
        "1:check_policy_requirement",
        "1:check_policy_provider_evidence",
    ]


def test_compact_retains_policy_evidence_without_source_identifiers() -> None:
    from .transport import compact

    policy = "7天无理由退货"
    fact = {
        "requirement": policy,
        "status": "met",
        "source_type": "faq",
        "source_id": "synthetic-source",
        "version_id": "synthetic-revision",
    }
    ui = {
        "shopping_context": {"policy_requirement": policy},
        "policy_checks": [{"sku_id": "SKU-A", **fact}],
        "blocks": [{"type": "catalog", "items": [{**item("SKU-A"), "policy_evidence": [fact]}]}],
    }
    data = compact(ui)
    assert data["policy_requirement"] == policy
    assert data["items"][0]["policy_evidence"] == [{"requirement": policy, "status": "met"}]
    assert data["policy_checks"] == [
        {"sku_id": "SKU-A", "status": "met", "requirement": policy, "has_source": True}
    ]
    assert "synthetic-source" not in str(data) and "synthetic-revision" not in str(data)
