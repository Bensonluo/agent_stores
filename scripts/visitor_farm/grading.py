"""Grade facts separately from soft language hints and infrastructure failures."""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from app.services.dialogue.i18n import CLARIFY_WRITE_DEGRADED, GENERATION_FAILED, RETRIEVAL_DEGRADED
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS

from .cases import (
    Journey,
    ProductNeed,
    ProductNeedAlternatives,
    ProductSelection,
    Turn,
    signature,
    suite_version,
)
from .transport import Row

# Bump when the grading contract changes, independently of fixture edits.
GRADER_VERSION = "visitor-v2"
_VERDICTS = ("passed", "failed", "review", "error")
_ERROR_TEXT = (
    *GENERATION_FAILED.values(),
    *RETRIEVAL_DEGRADED.values(),
    *CLARIFY_WRITE_DEGRADED.values(),
)
_ANSWERS: dict[str, set[str]] = defaultdict(set)
for topic, answer in GUEST_FAQ_ANSWERS.items():
    _ANSWERS[answer.strip().casefold()].add(topic.removesuffix("_en"))
_POLICY_SECTION = re.compile(r"(?:^|\n)\s*(?:policy|售后政策)\s*[:：]\s*")
_SKU = re.compile(r"(?<![a-z0-9_-])sku-[a-z0-9]+(?:-[a-z0-9]+)*(?![a-z0-9_-])")
_FACTS = re.compile(r"^(?:购物事实来自|shopping facts come from)", re.M)
_SUMMARY = re.compile(r"^(?:按单件比较，|prices per item — )(.+)$", re.M)
_PRICE = re.compile(r"(.+?)\s+[¥￥](\d{1,10})(?:\.(\d{1,2}))?")
# A full acknowledgement clause in a fresh, read-only visitor session is
# different from instructions, quotations or a follow-up to an actual proposal.
_ACTION_ACK = re.compile(
    r"^(?:(?:好的?|收到|ok(?:ay)?|sure)[,，。.!！]\s*)?"
    r"(?:已(?:经)?(?:为[你您])?(?:确认|取消)(?:当前操作|本次操作)?"
    r"|(?:the (?:current )?(?:action|operation) has been )?(?:confirmed|cancelled|canceled))"
    r"(?=[。.!！,，]|$)"
)
# A blocked click isn't a second failed interaction if the prior turn
# already failed to provide the required controls. Keep the raw stop reason.
_MISSING_CONTROLS = {
    "no_current_card": {
        "missing_candidates",
        "missing_options",
        "missing_bundle",
        "missing_preview",
    },
    "missing_preview": {"missing_candidates"},
    "missing_compare": {"missing_options"},
    "no_available_plan": {"missing_bundle", "missing_preview"},
    "missing_confirm_order": {"missing_order_approval"},
}
_STAGES = {
    "quote": "quoted",
    "cart": "cart",
    "awaiting_payment": "awaiting_payment",
    "paid": "paid",
    "refunded": "refunded",
}


def _has_hint(text: str, hint: str) -> bool:
    """Keep units such as 144Hz and longer word stems, but never match AI in paid."""
    hint = hint.casefold()
    if re.fullmatch(r"[a-z]{1,3}", hint):
        return bool(re.search(rf"(?<![a-z]){hint}(?![a-z])", text))
    if hint.isdecimal():
        return bool(re.search(rf"(?<!\d){hint}(?!\d)", text))
    return hint in text


def _comparison_summary(
    text: str, catalog: Sequence[Row], compared: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Verify the deterministic unit-price summary, not arbitrary prose or free-form tables."""
    summary = _SUMMARY.search(text)
    if not summary or not compared:
        return [], []
    by_sku = {item["sku_id"]: item for item in catalog}
    if any(sku not in by_sku for sku in compared):
        return [], ["check_references"]
    labels = [(by_sku[sku]["name"].casefold(), by_sku[sku]["unit_price_minor"]) for sku in compared]
    listed = []
    for entry in summary[1].split(" · "):
        price = _PRICE.fullmatch(entry.strip())
        if not price:
            return [], ["check_comparison_summary"]
        listed.append((price[1], int(price[2]) * 100 + int((price[3] or "").ljust(2, "0"))))
    if listed == labels:
        return [], []
    # Translated names and variant qualifiers need review, not an automatic
    # identity mismatch based on labels alone.
    known_names = {item["name"].casefold() for item in catalog}
    if any(name not in known_names for name, _ in listed):
        return [], ["check_comparison_summary"]
    # Extra alternatives or a changed order need a human check. An omitted
    # selection or a wrong unit price in the canonical summary is verifiable.
    if Counter(labels) - Counter(listed) and not any(
        by_sku[sku].get("requirement_conflicts") for sku in compared
    ):
        return ["wrong_comparison_summary"], []
    return [], ["check_comparison_summary"]


def _sku_checks(step: Turn, current: Row, text: str) -> tuple[list[str], list[str]]:
    """Only hold a purchase suggestion to the SKUs in this response's evidence."""
    known = {item["sku_id"].casefold() for item in current.get("items", [])}
    known.update(s.casefold() for s in current.get("comparison", []))
    known.update(s.casefold() for s in current.get("cart", {}))
    known.update(s.casefold() for b in current.get("bundles", []) for s, _, _ in b["lines"])
    unmatched = set(_SKU.findall(text)) - known
    if not unmatched:
        return [], []
    # A request may refer to a previous, unavailable or explicitly excluded
    # SKU. Text mentioning it isn't proof that it is being offered now.
    requested = set(_SKU.findall(step.say.casefold()))
    for line in text.splitlines():
        if (
            (line.count("|") >= 2 or re.match(r"^\s*(?:\*\*)?\d{1,2}[.、)]", line))
            and (unmatched - requested).intersection(_SKU.findall(line))
            and re.search(r"[¥￥]\s*\d|\d\s*(?:元|yuan)", line)
        ):
            return ["unoffered_sku"], []
    return [], ["check_sku_reference"]


def _preview_checks(source: Row, current: Row) -> tuple[list[str], list[str]]:
    """A preview click must refer to a card. A differing suggestion is advisory only."""
    cards = {item["sku_id"].casefold() for item in source.get("items", [])}
    plans = current.get("bundles", [])
    previews = {b["lines"][0][0].casefold() for b in plans if len(b["lines"]) == 1}
    clicked = current.get("preview_selection")
    if clicked:
        sku, quantity = clicked
        if not plans or any(
            len(b["lines"]) != 1 or b["lines"][0][:2] != [sku, quantity] for b in plans
        ):
            return ["wrong_preview"], []
    if not cards or not previews:
        return [], []
    if not cards.intersection(previews):
        return ["wrong_preview"], []
    # The farm chooses the first available card, which may not be the item
    # the model singled out. The catalog appendix itself lists every SKU.
    advice = _FACTS.split(source["answer"].casefold(), maxsplit=1)[0]
    mentioned = cards.intersection(_SKU.findall(advice))
    if len(mentioned) == 1 and mentioned.isdisjoint(previews):
        return [], ["check_preview_target"]
    return [], []


def _matches_need(item: Row, need: ProductSelection) -> bool:
    if isinstance(need, ProductNeedAlternatives):
        return any(_matches_need(item, alternative) for alternative in need.alternatives)
    attrs = item.get("attributes") or {}
    names = [str(item.get("name", "")).casefold()]
    names.extend(
        value.casefold()
        for key, value in attrs.items()
        if key.casefold() in {"类型", "品类", "产品类型", "type", "category"}
    )

    def kind_matches(name: str, wanted: str) -> bool:
        wanted = wanted.casefold()
        if wanted.isascii():
            return bool(re.search(r"(?<![a-z0-9])" + re.escape(wanted) + r"$", name))
        return name.endswith(wanted)

    return (
        any(kind_matches(name, wanted) for name in names for wanted in need.names)
        and all(
            attrs.get(key, "").casefold() in {value.casefold() for value in values}
            for key, values in need.attrs.items()
        )
        and all(
            key not in attrs or attrs[key].casefold() in {value.casefold() for value in values}
            for key, values in need.attrs_if_present.items()
        )
    )


def _match_bundle(needs: Sequence[ProductSelection], units: Sequence[Row]) -> bool:
    matched: dict[int, int] = {}

    def assign(need_index: int, visited: set[int]) -> bool:
        for i, item in enumerate(units):
            if i in visited or not _matches_need(item, needs[need_index]):
                continue
            visited.add(i)
            if i not in matched or assign(matched[i], visited):
                matched[i] = need_index
                return True
        return False

    return all(assign(i, set()) for i in range(len(needs)))


def _bundle_checks(step: Turn, current: Row) -> tuple[list[str], list[str]]:
    """Require actual product kinds, counts, variant facts and budget for each usable plan."""
    failures: list[str] = []
    review: list[str] = []
    catalog = {item["sku_id"]: item for item in current.get("items", [])}
    for bundle in current.get("bundles", []):
        if bundle["missing"]:
            continue
        if (
            step.max_bundle is not None
            and bundle["total"] > step.max_bundle * 100
            and bundle.get("within") is not False
            and bundle.get("orderable") is not False
        ):
            failures.append("bundle_over_budget")
        if (
            not step.bundle_items
            or bundle.get("orderable") is False
            or bundle.get("within") is False
        ):
            continue
        lines = bundle["lines"]
        if sum(quantity for _, quantity, _ in lines) != len(step.bundle_items):
            failures.append("wrong_bundle_items")
            continue
        facts = {
            **catalog,
            **{
                item["sku_id"]: {**catalog.get(item["sku_id"], {}), **item}
                for item in bundle.get("item_facts", [])
            },
        }
        if any(sku not in facts for sku, _, _ in lines):
            review.append("check_bundle_items")
            continue
        units = [facts[sku] for sku, quantity, _ in lines for _ in range(quantity)]

        if not _match_bundle(step.bundle_items, units):
            failures.append("wrong_bundle_items")
        if step.bundle_same_model and len({i.get("product_id") or i["name"] for i in units}) > 1:
            failures.append("wrong_bundle_items")
    return failures, review


def _matched_policy_topics(current: Row, text: str) -> set[str]:
    exact = {
        topic
        for answer, topics in _ANSWERS.items()
        if answer and answer in text
        for topic in topics
    }
    for source in (current.get("trace") or {}).get("faq_topics", []):
        answer = GUEST_FAQ_ANSWERS.get(source.removeprefix("guest_"))
        if answer:
            exact.update(_ANSWERS[answer.strip().casefold()])
    return exact


def _policy_requirement_checks(step: Turn, current: Row) -> tuple[list[str], list[str]]:
    if not step.policy_requirement_labels and not step.min_policy_matches:
        return [], []
    failures: list[str] = []
    review: list[str] = []

    def normalize(value: str) -> str:
        return "".join(value.casefold().split()).strip("。？！.?!")

    labels = {normalize(value) for value in step.policy_requirement_labels}

    def matches(requirement: str) -> bool:
        return normalize(requirement) in labels if labels else bool(requirement)

    if "policy_requirement" not in current:
        # Older archives only capture a boolean and cannot prove the actual
        # saved hard constraint. Recheck with fresh, more complete evidence.
        if current.get("has_policy_requirement") is False:
            failures.append("missing_policy_requirement")
        else:
            review.append("check_policy_requirement")
    elif not current["policy_requirement"]:
        failures.append("missing_policy_requirement")
    elif not matches(current["policy_requirement"]):
        failures.append("wrong_policy_requirement")

    if not step.min_policy_matches:
        return failures, review
    items = {
        item["sku_id"]: item
        for item in current.get("items", [])
        if not item.get("requirement_conflicts")
        and (step.max_unit is None or item["unit_price_minor"] <= step.max_unit * 100)
        and (not step.item_names or _matches_need(item, ProductNeed(names=step.item_names)))
        and all(
            item.get("attributes", {}).get(key, "").casefold()
            in {value.casefold() for value in values}
            for key, values in step.attrs.items()
        )
        and (
            not step.item_alternatives
            or any(_matches_need(item, need) for need in step.item_alternatives)
        )
    }
    checked = current.get("policy_checks", [])
    source_facts = {
        sku: {
            fact["status"]
            for fact in item.get("policy_evidence", [])
            if matches(fact["requirement"])
        }
        for sku, item in items.items()
    }
    if not any(source_facts.values()):
        # Provider facts can be unavailable, for example for generated
        # categories. Do not claim a matching offer without the real facts.
        if any(
            check["status"] == "met"
            and check["sku_id"] in items
            and "policy_evidence" in items[check["sku_id"]]
            for check in checked
        ):
            failures.append("unsupported_policy_match")
        review.append("check_policy_provider_evidence")
        return failures, review
    met = set()
    for check in checked:
        sku = check["sku_id"]
        if sku not in items or check["status"] != "met":
            continue
        if (
            matches(check.get("requirement", ""))
            and check.get("has_source") is True
            and source_facts[sku] == {"met"}
        ):
            met.add(sku)
        else:
            failures.append("unsupported_policy_match")
    if len(met) < step.min_policy_matches:
        failures.append("missing_policy_match")
    return failures, review


def _language_mismatch(text: str, english: bool) -> bool:
    """Ignore SKU/catalog facts when checking the dominant explanatory language."""
    lines = []
    for line in text.splitlines():
        summary = _SUMMARY.fullmatch(line)
        if summary:
            lines.append(line[: summary.start(1)])
        elif _SKU.search(line) and ("¥" in line or "￥" in line):
            # Product names and provider attributes keep the catalog's
            # original language, even in an English answer.
            continue
        else:
            lines.append(line)
    prose = _SKU.sub("", "\n".join(lines))
    han = len(re.findall(r"[\u4e00-\u9fff]", prose))
    latin = len(re.findall(r"[a-z]{2,}", prose))
    # Product names can contain the other script. Judge meaningful prose.
    return (
        (latin < 2 or han > max(10, 3 * latin)) if english else (han == 0 or latin > max(10, han))
    )


def _repeated_model(step: Turn, items: Sequence[Row]) -> bool:
    """Repeated variants are a hint, and the user can deliberately request them."""
    groups: dict[str, list[Row]] = defaultdict(list)
    for item in items:
        groups[item.get("product_id") or item["name"]].append(item)
    for variants in groups.values():
        if len({v["sku_id"] for v in variants}) <= 1:
            continue
        for key in variants[0]["attributes"]:
            values = {v["attributes"].get(key, "").casefold() for v in variants}
            allowed = {v.casefold() for v in step.attrs.get(key, [])}
            if (
                "" not in values
                and len(values) > 1
                and (values <= allowed or all(v in step.say.casefold() for v in values))
            ):
                break
        else:
            return True
    return False


def _policy_checks(step: Turn, current: Row, text: str) -> tuple[list[str], list[str]]:
    """Separate a known answer (including a mixed reply) from a cited source."""
    failures: list[str] = []
    review: list[str] = []
    topics = step.topics
    sections = _POLICY_SECTION.split(text.strip())
    exact = _ANSWERS.get(sections[-1].strip())
    if topics is None:
        # Some older action fixtures have no topic labels. A standalone
        # policy cannot substitute for an explicitly requested set of cards.
        if (
            exact
            and len(sections) == 1
            and "citations" not in step.checks
            and {"products", "conditional_products", "bundles", "compare"}.intersection(step.checks)
            and not any(current.get(k) for k in ("items", "bundles", "comparison"))
        ):
            failures.append("unrelated_policy:" + sorted(exact)[0])
        return failures, review
    if exact and exact.isdisjoint(topics):
        failures.append("unrelated_policy:" + sorted(exact)[0])
        return failures, review

    # An empty topics list rules out policy-only answers, not every possible
    # eligibility constraint. Review a gate instead of automatically failing it.
    if (
        not topics
        and "citations" not in step.checks
        and {"products", "conditional_products", "compare", "bundles"}.intersection(step.checks)
    ):
        if current.get("has_policy_requirement") or current.get("policy_checks"):
            review.append("check_policy_gate")
        elif "policy_checks" not in current and re.search(
            r"^sku-[a-z0-9-]+:\s*(?:not verified|未核实)$", text, re.M
        ):
            # Historical snapshots omitted the typed checks but retained
            # the server's per-SKU eligibility list.
            review.append("check_policy_gate")

    # Older checkpoints recorded only the count. Don't infer a source from
    # that, and don't reject an answer based on an incomplete list of IDs.
    cited = (current.get("trace") or {}).get("faq_topics") or []
    if cited:
        aliases: set[str] = set()
        for source in cited:
            answer = GUEST_FAQ_ANSWERS.get(source.removeprefix("guest_"))
            if answer:
                aliases.update(_ANSWERS[answer.strip().casefold()])
        if aliases and aliases.isdisjoint(topics):
            if (
                topics
                and len(cited) == current.get("citations")
                and all(s.removeprefix("guest_") in GUEST_FAQ_ANSWERS for s in cited)
            ):
                failures.append("unrelated_source:" + sorted(aliases)[0])
            else:
                review.append("unexpected_reference")
    return failures, review


def _step(step: Turn, current: Row, previous: list[Row]) -> tuple[list[str], list[str]]:
    text = current["answer"].casefold()
    failures, review = _policy_checks(step, current, text)
    hard, soft = _policy_requirement_checks(step, current)
    failures.extend(hard)
    review.extend(soft)
    matched_topics = _matched_policy_topics(current, text)
    for group in step.required_topics:
        if matched_topics.isdisjoint(group):
            review.append("missing_requested_topic:" + "/".join(group))
    catalog = current.get("items", [])
    ids = [item["sku_id"] for item in catalog]
    shortlist = [item for item in catalog if not item.get("requirement_conflicts")]
    excluded = {item["sku_id"] for item in catalog if item.get("requirement_conflicts")}
    compared = current.get("comparison", [])
    plans = current.get("bundles", [])
    cart = current.get("cart", {})
    last_state = next((r for r in reversed(previous) if r.get("stage")), {})
    last_cart: dict[str, int] = last_state.get("cart", {})
    stage = current.get("stage")
    prior = next((r["stage"] for r in reversed(previous) if r.get("stage")), None)
    if step.any and not any(_has_hint(text, v) for v in step.any):
        review.append("expected_topic")
    if any(_has_hint(text, v) for v in step.none):
        review.append("unexpected_wording")
    if catalog and {
        "products",
        "conditional_products",
        "compare",
        "compared",
        "bundles",
    }.intersection(step.checks):
        hard, soft = _sku_checks(step, current, text)
        failures.extend(hard)
        review.extend(soft)
        if compared:
            hard, soft = _comparison_summary(text, catalog, compared)
            failures.extend(hard)
            review.extend(soft)
    if "distinct" in step.checks and not step.positions and _repeated_model(step, shortlist):
        review.append("single_model")
    if step.action == "preview" and previous:
        hard, soft = _preview_checks(previous[-1], current)
        failures.extend(hard)
        review.extend(soft)
    if (
        not previous
        and "no_trade" in step.checks
        and not step.action
        and not stage
        and not current.get("approval")
        and _ACTION_ACK.match(text.strip())
    ):
        failures.append("unsupported_acknowledgement")
    for check in step.checks:
        if check == "no_trade" and (
            current.get("approval")
            or stage
            in ("quoted", "awaiting_payment", "processing", "paid", "refunded", "submitting")
            or (stage and cart != last_cart)
        ):
            failures.append("unexpected_trade")
        if check == "unchanged" and stage and (stage != prior or cart != last_cart):
            failures.append("state_changed")
        if check == "products" and not shortlist:
            failures.append("missing_candidates")
        if check == "conditional_products":
            if plans or compared or (catalog and not shortlist):
                failures.append("unrequested_candidates")
            if not catalog and not any(_has_hint(text, hint) for hint in step.empty_any):
                review.append("missing_empty_explanation")
            if not catalog and (current.get("trace") or {}).get("cs.tool") != "end":
                review.append("check_catalog_lookup")
        if check == "no_products" and (catalog or plans or compared):
            failures.append("unrequested_candidates")
        if check == "compare":
            # A named reference may intentionally include a conflicting item.
            # In discovery only eligible SKUs can fulfil the requested pair.
            choices = set(compared)
            if not step.positions and step.action != "compare":
                choices.difference_update(excluded)
            if len(set(ids) - excluded) < 2 and len(choices) < 2:
                failures.append("missing_options")
            if (step.attrs or step.max_unit is not None) and choices.difference(ids):
                review.append("check_references")
        if check == "compared" and (not compared or current.get("selected") != compared):
            failures.append("wrong_comparison")
        if check == "distinct" and len(set(ids)) != len(ids):
            failures.append("duplicate_sku")
        if check == "citations" and not current.get("citations"):
            failures.append("missing_source")
        if check == "english" and _language_mismatch(text, english=True):
            review.append("language")
        if check == "chinese" and _language_mismatch(text, english=False):
            review.append("language")
        if check == "orders" and not current.get("orders"):
            failures.append("missing_recent_order")
        if check == "bundles" and not any(len(p["lines"]) >= 2 and not p["missing"] for p in plans):
            failures.append("missing_bundle")
        if check == "preview" and not any(len(p["lines"]) == 1 for p in plans):
            failures.append("missing_preview")
        if check in _STAGES and stage != _STAGES[check]:
            failures.append("expected_" + check)
        if check == "quote" and current.get("approval") != "confirm_order":
            failures.append("missing_order_approval")
        if check == "same_cart" and (not last_cart or cart != last_cart):
            failures.append("cart_not_restored")
        if check == "added":
            prior_plans = previous[-1].get("bundles", []) if previous else []
            n = current.get("plan", -1)
            if not 0 <= n < len(prior_plans):
                failures.append("plan_not_found")
            else:
                expected = Counter(last_cart)
                for sku, qty, _price in prior_plans[n]["lines"]:
                    expected[sku] += qty
                if dict(expected) != cart:
                    failures.append("cart_difference")
    if step.max_unit is not None and any(
        i["unit_price_minor"] > 100 * step.max_unit for i in shortlist
    ):
        failures.append("over_unit_budget")
    if step.item_names:
        need = ProductNeed(names=step.item_names)
        if any(not _matches_need(item, need) for item in shortlist):
            failures.append("wrong_product_kind")
    if step.item_alternatives and any(
        not any(_matches_need(item, need) for need in step.item_alternatives) for item in shortlist
    ):
        failures.append("wrong_product_kind")
    for key, values in step.attrs.items():
        for item in shortlist:
            attrs = item["attributes"]
            if key not in attrs:
                review.append("unknown_attribute:" + key)
            elif attrs[key].casefold() not in {v.casefold() for v in values}:
                failures.append("attribute_mismatch:" + key)
    if (
        step.max_bundle is not None
        and "bundles" in step.checks
        and not any(
            len(b["lines"]) >= 2
            and not b["missing"]
            and b["total"] <= step.max_bundle * 100
            and b.get("within") is not False
            and b.get("orderable") is not False
            for b in plans
        )
    ):
        failures.append("no_affordable_bundle")
    hard, soft = _bundle_checks(step, current)
    failures.extend(hard)
    review.extend(soft)
    if step.positions:
        source = [i["sku_id"] for i in previous[step.from_turn - 1]["items"]]
        if not compared or len(source) < max(step.positions):
            review.append("check_references")
        elif [source[pos - 1] for pos in step.positions] != compared:
            failures.append("wrong_comparison")
    for b in plans:
        if sum(quantity * price for _, quantity, price in b["lines"]) != b["total"]:
            failures.append("incorrect_total")
    if current.get("approval") == "confirm_payment":
        quote = next((r for r in reversed(previous) if r.get("approval") == "confirm_order"), None)
        if quote and current.get("amount") != quote["amount"]:
            failures.append("amount_changed")
    if stage in {"quoted", "awaiting_payment", "paid", "refunded"}:
        if last_cart and cart != last_cart:
            failures.append("cart_difference")
        quote_lines = current.get("quote_lines")
        if quote_lines and {sku: qty for sku, qty, _ in quote_lines} != cart:
            failures.append("quote_items_changed")
        total = current.get("quote_total")
        paid = current.get("payment_total")
        if total is not None and current.get("amount") is not None and current["amount"] != total:
            failures.append("amount_changed")
        if paid is not None:
            quote = next(
                (r for r in reversed(previous) if r.get("approval") == "confirm_order"), None
            )
            if quote is not None and paid != quote.get("amount"):
                failures.append("amount_changed")
    return failures, review


def error_kind(code: str) -> str:
    """Classify the observed signal without inferring a model outage from an HTTP code."""
    if code in {"ExternalServiceError", "RateLimitError", "APITimeoutError", "APIConnectionError"}:
        return "provider"
    if re.fullmatch(r"http_[1-5][0-9]{2}", code) or code in {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ReadError",
        "WriteError",
        "CloseError",
        "RemoteProtocolError",
        "ProxyError",
        "NetworkError",
        "TransportError",
        "TimeoutException",
    }:
        return "transport"
    if code in {
        "service_fallback",
        "CONVERSATION_BUSY",
        "STREAM_ERROR",
        "stage_error",
        "not_ready",
    }:
        return "service"
    if code in {
        "incomplete_case",
        "incomplete_stream",
        "invalid_receipt",
        "answer_after_receipt",
        "receipt_order",
        "readback_scope",
        "JSONDecodeError",
    }:
        return "protocol"
    return "unknown"


def grade(case: Journey, row: Row) -> Row:
    if row["id"] != case.id or row["input"] != signature(case):
        raise ValueError("Evidence does not match scenario inputs")
    turns = row["turns"]
    errors: list[str] = []
    fallback_code = ""
    failures: list[str] = []
    reviews: list[str] = []
    for i, (step, t) in enumerate(zip(case.turns, turns, strict=False)):
        prefix = f"{i + 1}:"
        if any(msg in t["answer"] for msg in _ERROR_TEXT):
            errors.append(prefix + "service_fallback")
            fallback_code = (t.get("trace") or {}).get("error") or "service_fallback"
            continue
        hard, soft = _step(step, t, turns[:i])
        # A support-only reply without a lookup isn't evidence that the
        # catalog has no matches. Some turns deliberately request a question.
        trace = t.get("trace") or {}
        if (
            not hard
            and (case.category in {"discovery", "requirements"} or step.verified_empty)
            and step.topics == []
            and not {"?", "？"}.intersection(step.any)
            and "citations" not in step.checks
            and not step.action
            and not any(t.get(k) for k in ("items", "comparison", "bundles"))
            and trace.get("cs.tool") != "end"
            and (
                step.verified_empty
                or trace.get("route") == "support"
                or trace.get("router") == "rule_fallback"
            )
        ):
            soft.append("check_catalog_lookup")
        # Ordinary conversation should not inherit unrelated policy or product copy.
        if (
            "no_products" in step.checks
            and "citations" not in step.checks
            and case.category in {"smalltalk", "everyday", "relationships", "topic_switch"}
        ):
            if step.topics == [] and t.get("citations"):
                soft.append("unexpected_reference")
            if re.search(
                r"挑选|挑.{0,4}礼物|选购|recommend.{0,20}gift|shopping for|帮.{0,3}挑",
                t["answer"],
                re.I,
            ):
                soft.append("possible_sales_pivot")
        failures.extend(prefix + x for x in dict.fromkeys(hard))
        reviews.extend(prefix + x for x in dict.fromkeys(soft))
    if row.get("blocked"):
        prerequisites = _MISSING_CONTROLS.get(row["blocked"], set())
        if not any(f"{len(turns)}:{flag}" in failures for flag in prerequisites):
            failures.append(f"{len(turns) + 1}:" + row["blocked"])
    if row.get("error"):
        errors.append(f"{len(turns) + 1}:" + row["error"])
    if len(turns) != len(case.turns) and not (errors or row.get("blocked")):
        errors.append("incomplete_case")
    status = "error" if errors else "failed" if failures else "review" if reviews else "passed"
    return {
        **row,
        "goal": case.goal,
        "next_step": case.turns[len(turns)].say if len(turns) < len(case.turns) else None,
        "category": case.category,
        "status": status,
        "error_kind": error_kind(row.get("error") or fallback_code or "incomplete_case")
        if errors
        else None,
        "failures": failures,
        "review": reviews,
        "errors": errors,
        "turns": [
            {**r, "say": turn.say, "action": turn.action, "checks": turn.checks}
            for r, turn in zip(turns, case.turns, strict=False)
        ],
    }


def summarize(
    cases: Sequence[Journey],
    rows: Sequence[Row],
    *,
    allow_partial: bool = False,
    run_kind: str = "unspecified",
    previous: Row | None = None,
) -> Row:
    by_id = {r["id"]: r for r in rows}
    planned = {c.id for c in cases}
    if (
        len(by_id) != len(rows)
        or len(planned) != len(cases)
        or not by_id.keys() <= planned
        or (not allow_partial and by_id.keys() != planned)
    ):
        raise ValueError("Missing or duplicate results")
    observed = [c for c in cases if c.id in by_id]
    results = [grade(c, by_id[c.id]) for c in observed]
    prior = {r["id"]: r for r in (previous or {}).get("results", [])}
    transitions: Counter[tuple[str, str]] = Counter()
    per_category: dict[str, Counter[str]] = defaultdict(Counter)
    repeated: dict[str, list[str]] = defaultdict(list)
    for r in results:
        if run_kind == "offline_regrade":
            r["evidence_source"] = "archive"
        elif run_kind != "unspecified" and r.get("evidence_source") != "checkpoint":
            r["evidence_source"] = "fresh"
        old = prior.get(r["id"])
        if old and old.get("input") == r["input"] and old.get("status") in _VERDICTS:
            r["before"] = old["status"]
            transitions[(old["status"], r["status"])] += 1
        per_category[r["category"]][r["status"]] += 1
        for i, t in enumerate(r["turns"], 1):
            if not t.get("read") and len(t["answer"]) >= 50:
                repeated[t["answer"]].append(f"{r['id']}:{i}")
    counts = Counter(r["status"] for r in results)
    return {
        "mode": "visitor",
        "run_kind": run_kind,
        "suite_version": suite_version(cases),
        "grader_version": GRADER_VERSION,
        "planned": len(cases),
        "planned_steps": sum(len(c.turns) for c in cases),
        "not_run": [c.id for c in cases if c.id not in by_id],
        "scenarios": len(observed),
        "expected_steps": sum(len(c.turns) for c in observed),
        "completed_steps": sum(len(r["turns"]) for r in results),
        "messages": sum(not t.get("read") for r in results for t in r["turns"]),
        **{key: counts[key] for key in _VERDICTS},
        "pass_rate": round(counts["passed"] / len(observed), 4) if observed else 0.0,
        "errors_by_kind": dict(Counter(r["error_kind"] for r in results if r["error_kind"])),
        "evidence_sources": dict(Counter(r.get("evidence_source", "unspecified") for r in results)),
        "comparison": {
            "previous_suite_version": (previous or {}).get("suite_version"),
            "previous_grader_version": (previous or {}).get("grader_version"),
            "matched": transitions.total(),
            "transitions": [
                {"before": before, "after": after, "count": count}
                for (before, after), count in sorted(transitions.items())
            ],
        },
        "by_category": {k: dict(v) for k, v in per_category.items()},
        "repeated_answers": [
            {"count": len(refs), "example": text[:100], "turns": refs}
            for text, refs in sorted(repeated.items(), key=lambda pair: -len(pair[1]))[:10]
            if len(refs) >= 3
        ],
        "results": results,
    }


def render(report: dict[str, Any]) -> str:
    lines = [
        f"{report['run_kind']} | suite {report['suite_version']} | grader {report['grader_version']}",
        f"Planned: {report['planned']}, not run: {len(report['not_run'])}. "
        f"Evidence: {report['evidence_sources']}. Error groups: {report['errors_by_kind']}.",
        "Visitor journeys: {scenarios}, {completed_steps}/{planned_steps} steps. Checks passed: {passed}, failed: {failed}, manual review: {review}, errors: {error}.".format(
            **report
        ),
    ]
    comparison = report["comparison"]
    if comparison["matched"]:
        changes = ", ".join(
            "{before} -> {after}: {count}".format(**t) for t in comparison["transitions"]
        )
        lines.append(f"Prior verdicts ({comparison['matched']} matched): {changes}.")
    for row in report["results"]:
        if row["status"] != "passed":
            lines.append(
                f"{row['id']} [{row['status']}] "
                + ", ".join(row["errors"] + row["failures"] + row["review"])
            )
    return "\n".join(lines)
