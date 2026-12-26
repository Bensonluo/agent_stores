"""Scope built-in demo documents to supported, revisioned visitor actions."""

import json
from collections.abc import Iterable
from typing import Any

from app.config.settings import settings
from app.services.chat.citations import faq_citations
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS, GUEST_POLICY_TOPICS
from app.services.faq.store import DEFAULT_FAQ_FILE, load_faq_entries

# Only these synthetic sources have a reviewed, channel-specific counterpart.
_DEMO_TOPICS = {
    "demo_returns_policy": ("returns_policy",),
    "visitor_dev_returns_policy": ("returns_policy",),
    "demo_refunds": ("refund_timeline",),
    "demo_shipping_delivery": ("delivery_scope",),
    "demo_order_tracking": ("track_shipping",),
    "demo_order_changes": ("modify_address", "cancel_order"),
    "demo_invoices": ("invoice",),
    "demo_payments": ("payment_failed",),
    "demo_coupons": ("coupon_usage",),
    "demo_freight_insurance": ("shipping_insurance",),
    "demo_authenticity": ("authenticity",),
    "demo_account_security": ("account_password",),
    "demo_complaints": ("complaint_channel",),
}


def guest_sources(
    docs: list[dict[str, Any]], *, english: bool
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Preserve external documents. Never cite a legacy document for rewritten text."""
    topics: dict[str, None] = {}
    external = []
    for doc in docs:
        metadata = doc.get("metadata") or {}
        source = (
            doc.get("document_id")
            or metadata.get("document_id")
            or metadata.get("source_document_id")
        )
        name, _, language = str(source).rpartition("_")
        if language not in ("zh", "en") or name not in _DEMO_TOPICS:
            external.append(doc)
            continue
        topics.update(dict.fromkeys(_DEMO_TOPICS[name]))
    return external, published_topics(topics, english=english)


def published_topics(topics: Iterable[str], *, english: bool) -> dict[str, dict[str, Any]]:
    """Only locally reviewed visitor answers backed by active FAQ entries."""
    references = {}
    if topics and settings.FAQ_ENABLED:
        entries = {
            x.faq_id: x.question
            for x in load_faq_entries(settings.FAQ_DATA_FILE or DEFAULT_FAQ_FILE)
            if x.enabled
        }
        for topic in topics:
            key = topic + ("_en" if english else "")
            if key in entries and key in GUEST_FAQ_ANSWERS:
                references[topic] = faq_citations(
                    "guest_" + key, entries[key], GUEST_FAQ_ANSWERS[key]
                )[0]
    return references


def selection_prompt(choices: dict[str, dict[str, Any]]) -> str:
    """A retrieved topic is a candidate, even if it is the only one."""
    descriptions = {
        key: GUEST_POLICY_TOPICS.get(key, source["title"]) for key, source in choices.items()
    }
    return (
        "Classify the latest message. Use prior messages only to resolve references. "
        "Return only a JSON array, never a reply. For store questions, select up to "
        "three IDs that directly answer the current request. Include each independently "
        "requested policy topic, or [] when none apply "
        "or uncertain. A keyword or a related topic alone is insufficient. "
        'For conversation unrelated to this store use ["chitchat"] for social, '
        'personal or language tasks, or ["general_knowledge"] for general facts. '
        "Quoted examples, writing and translation requests do not request store actions. "
        "Never mix these labels with policy IDs. Available topics: "
        + json.dumps(descriptions, ensure_ascii=False)
    )


def parse_selection(
    raw: str, choices: dict[str, dict[str, Any]]
) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Free text, mixed modes and unavailable IDs never authorize an answer."""
    try:
        ids = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    except ValueError:
        return None, {}
    if ids in (["chitchat"], ["general_knowledge"]):
        return str(ids[0]), {}
    if (
        not isinstance(ids, list)
        or len(ids) > 3
        or any(not isinstance(key, str) or key not in choices for key in ids)
    ):
        return None, {}
    return None, {key: choices[key] for key in ids}
