"""Synthetic merchant participation with versioned, SKU-scoped evidence."""

from functools import lru_cache

from app.models.schemas.citation import faq_version
from app.models.schemas.commerce import ItemPolicyEvidence
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS
from app.services.faq.store import DEFAULT_FAQ_FILE, load_faq_entries


@lru_cache(maxsize=1)
def _published_revisions() -> tuple[tuple[str, str, str], ...]:
    requirements = {
        "returns_policy": "7天无理由退货",
        "returns_policy_en": "7-day no-reason returns",
    }
    return tuple(
        (
            requirements[entry.faq_id],
            "guest_" + entry.faq_id,
            faq_version("guest_" + entry.faq_id, entry.question, GUEST_FAQ_ANSWERS[entry.faq_id]),
        )
        for entry in load_faq_entries(DEFAULT_FAQ_FILE)
        if entry.enabled and entry.faq_id in requirements
    )


def return_evidence(brand_index: int) -> list[ItemPolicyEvidence]:
    # The demo models a few participating merchants, one explicit opt-out
    # and an unreported remainder. Do not infer participation from product text.
    if brand_index not in (0, 1, 2, 3):
        return []
    return [
        ItemPolicyEvidence(
            requirement=requirement,
            status="excluded" if brand_index == 1 else "met",
            source_type="faq",
            source_id=source,
            version_id=version,
        )
        for requirement, source, version in _published_revisions()
    ]
