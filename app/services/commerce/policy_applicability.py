"""Bind item-specific provider facts to the exact cited policy version."""

from typing import Any

from sqlalchemy import select

from app.config.settings import settings
from app.core.exceptions import ValidationError
from app.models.database.document import Document
from app.models.database.message import Message
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import CartBlock, CatalogItem, CommerceView, PolicyCheck
from app.services.chat.citations import faq_citations, normalize_citations
from app.services.faq.guest_answers import GUEST_FAQ_ANSWERS
from app.services.faq.store import DEFAULT_FAQ_FILE, load_faq_entries


def same_policy_requirement(fact: str, requested: str) -> bool:
    """Only equivalent, complete labels may share an SKU evidence code.

    No substring matching: opened returns, longer windows, free postage and
    mixed conditions cannot inherit a standard, unopened return entitlement.
    """
    if fact == requested:
        return True
    from app.services.faq.guest_answers import STANDARD_RETURNS

    def key(value: str) -> str:
        return "".join(value.lower().split()).strip("。？！.?!")

    return any(key(fact) in labels and key(requested) in labels for labels in STANDARD_RETURNS)


def policy_checks(
    items: list[CatalogItem], requirement: str, citations: list[dict[str, Any]]
) -> list[PolicyCheck]:
    references = {
        (
            c["source_type"],
            c.get("faq_id") if c["source_type"] == "faq" else c.get("document_id"),
            c.get("version_id"),
        )
        for c in normalize_citations(citations)
        if c["source_type"] in {"faq", "document"}
        and c.get("version_id")
        and isinstance(c.get("excerpt"), str)
        and c["excerpt"].strip()
    }
    results: list[PolicyCheck] = []
    for item in items[:5]:
        matches = [
            fact
            for fact in item.policy_evidence
            if same_policy_requirement(fact.requirement, requirement)
            and (fact.source_type, fact.source_id, fact.version_id) in references
        ]
        # Conflicting evidence, uncited facts and generic policy remain unknown.
        if not matches or len({fact.status for fact in matches}) != 1:
            results.append(PolicyCheck(sku_id=item.sku_id, requirement=requirement))
        else:
            fact = matches[0]
            results.append(
                PolicyCheck(
                    sku_id=item.sku_id,
                    requirement=requirement,
                    status=fact.status,
                    source_type=fact.source_type,
                    source_id=fact.source_id,
                    version_id=fact.version_id,
                )
            )
    return results


async def require_supported_additions(
    conversation: Any,
    owner: int,
    session_id: int,
    purchase_id: str,
    version: int,
    skus: list[str],
    *,
    require_shown: bool = True,
) -> None:
    """Revalidate newly added SKUs against the latest cited requirement snapshot."""
    if not skus:
        return
    context = await conversation._shopping_context(owner, session_id)
    requirement = context.get("policy_requirement")
    if not isinstance(requirement, str) or not requirement.strip():
        return
    async with conversation.coordinator.sessions() as db:
        rows = (
            await db.scalars(
                select(Message)
                .where(Message.session_id == session_id, Message.role == MessageRole.ASSISTANT)
                .order_by(Message.id.desc())
                .limit(100)
            )
        ).all()
    metadata = next(
        (
            row.message_metadata
            for row in rows
            if isinstance(row.message_metadata, dict)
            and isinstance(row.message_metadata.get("commerce_ui"), dict)
        ),
        None,
    )
    if not metadata:
        raise ValidationError("尚未确认商品符合必要条件，请先核实或调整需求。")
    try:
        saved = CommerceView.model_validate(metadata["commerce_ui"])
        from app.services.commerce.conversation import _same_shopping_needs

        if (
            saved.purchase_id != purchase_id
            or saved.version != version
            or not _same_shopping_needs(saved.shopping_context, context)
        ):
            raise ValueError("stale requirement snapshot")
        citations = await current_policy_citations(conversation, metadata.get("citations"))
        saved_skus = {
            check.sku_id
            for check in saved.policy_checks
            if check.requirement == requirement and check.status == "met"
        }
        if require_shown and not set(skus).issubset(saved_skus):
            raise ValueError("no matching saved eligibility")
        facts = [await conversation.purchases.port.get_product(owner, sku) for sku in skus]
        checked = [
            check
            for start in range(0, len(facts), 5)
            for check in policy_checks(facts[start : start + 5], requirement, citations)
        ]
        if len(checked) != len(skus) or any(check.status != "met" for check in checked):
            raise ValueError("eligibility is unknown or excluded")
    except Exception as exc:
        raise ValidationError("尚未确认商品符合必要条件，请先核实或调整需求。") from exc


async def prior_requirement_citations(
    conversation: Any, session_id: int, requirement: str
) -> list[dict[str, Any]]:
    """Reuse the previous receipt's cited version only for the same requirement."""
    async with conversation.coordinator.sessions() as db:
        rows = (
            await db.scalars(
                select(Message)
                .where(Message.session_id == session_id, Message.role == MessageRole.ASSISTANT)
                .order_by(Message.id.desc())
                .limit(100)
            )
        ).all()
    for row in rows:
        metadata = row.message_metadata
        if not isinstance(metadata, dict) or not isinstance(metadata.get("commerce_ui"), dict):
            continue
        try:
            view = CommerceView.model_validate(metadata["commerce_ui"])
            context = view.shopping_context or {}
            if context.get("policy_requirement") != requirement:
                return []
            return await current_policy_citations(conversation, metadata.get("citations"))
        except Exception:
            return []
    return []


async def current_policy_citations(conversation: Any, raw: object) -> list[dict[str, Any]]:
    """Keep only sources whose cited version is the current active version.

    Unknown IDs, disabled/missing FAQs, inactive documents and unavailable
    stores fail closed. Historical messages retain their original citations.
    """
    citations = normalize_citations(raw)
    if not citations:
        return []
    faq_entries = {}
    if settings.FAQ_ENABLED and any(c.get("source_type") == "faq" for c in citations):
        faq_entries = {
            entry.faq_id: entry
            for entry in load_faq_entries(settings.FAQ_DATA_FILE or DEFAULT_FAQ_FILE)
        }
    doc_ids = {
        c.get("document_id")
        for c in citations
        if c.get("source_type") == "document" and c.get("document_id")
    }
    docs: dict[str, str | None] = {}
    if doc_ids:
        try:
            async with conversation.coordinator.sessions() as db:
                rows = (
                    await db.scalars(
                        select(Document).where(
                            Document.external_doc_id.in_(doc_ids), Document.is_active.is_(True)
                        )
                    )
                ).all()
                docs = {row.external_doc_id: row.active_version_id for row in rows}
        except Exception:
            return []
    current = []
    for citation in citations:
        source = citation.get("source_type")
        if source == "faq":
            identifier = citation.get("faq_id")
            if not isinstance(identifier, str):
                continue
            guest = identifier.startswith("guest_")
            key = identifier[6:] if guest else identifier
            entry = faq_entries.get(key)
            if not entry or not entry.enabled or (guest and key not in GUEST_FAQ_ANSWERS):
                continue
            answer = GUEST_FAQ_ANSWERS[key] if guest else entry.answer
            expected = faq_citations(identifier, entry.question, answer)
            if expected and citation.get("version_id") == expected[0].get("version_id"):
                current.append(citation)
        elif source == "document":
            document_id = citation.get("document_id")
            if (
                isinstance(document_id, str)
                and citation.get("version_id")
                and docs.get(document_id) == citation.get("version_id")
            ):
                current.append(citation)
    return current


async def require_supported_cart(
    conversation: Any, owner: int, session_id: int, view: CommerceView
) -> None:
    """A required policy must cover the entire cart before quoting or ordering."""
    context = await conversation._shopping_context(owner, session_id)
    if not context.get("policy_requirement"):
        return
    cart = next((block.cart for block in view.blocks if isinstance(block, CartBlock)), None)
    if cart is None or not cart.lines:
        raise ValidationError("尚未确认购物车商品符合必要条件，请先核实或调整需求。")
    # The presentation is intentionally capped at five checks. At checkout
    # revalidate every existing line, including those beyond that display cap.
    await require_supported_additions(
        conversation,
        owner,
        session_id,
        view.purchase_id,
        view.version,
        [line.sku_id for line in cart.lines],
        require_shown=False,
    )
