"""Only exact SKU-scoped facts tied to cited policy versions are decisive."""

from typing import Any

from app.models.schemas.commerce import CatalogItem, ItemPolicyEvidence
from app.services.commerce.policy_applicability import policy_checks
from app.tests.unit.services.commerce.test_staged_confirmation import (
    OWNER,
    CountingPlanner,
    _conversation,
    _quoted,
    _session_key,
)
from app.tests.unit.services.commerce.test_staged_confirmation import (
    shop as shop,
)


def item(*facts: ItemPolicyEvidence) -> CatalogItem:
    return CatalogItem(
        product_id="p",
        sku_id="s",
        name="n",
        description="",
        attributes={},
        unit_price_minor=100,
        available_quantity=2,
        max_order_quantity=2,
        policy_evidence=list(facts),
    )


def fact(status: str, **changes: str) -> ItemPolicyEvidence:
    return ItemPolicyEvidence(
        **{
            "requirement": "opened return?",
            "status": status,
            "source_type": "faq",
            "source_id": "return-1",
            "version_id": "v1",
            **changes,
        }
    )


def ref(version: str = "v1") -> dict[str, Any]:
    return {
        "source_type": "faq",
        "faq_id": "return-1",
        "version_id": version,
        "excerpt": "product-specific policy",
    }


def test_cited_item_evidence_can_confirm_or_exclude():
    for status in ("met", "excluded"):
        check = policy_checks([item(fact(status))], "opened return?", [ref()])[0]
        assert check.status == status
        assert (check.source_id, check.version_id) == ("return-1", "v1")


def test_general_missing_mismatch_and_conflicting_evidence_are_unknown():
    cases = [
        (item(), [ref()]),
        (item(fact("met")), []),
        (item(fact("met")), [ref("v2")]),
        (item(fact("met")), [{**ref(), "excerpt": ""}]),
        (item(fact("met", requirement="other?")), [ref()]),
        (item(fact("met"), fact("excluded")), [ref()]),
    ]
    for product, citations in cases:
        check = policy_checks([product], "opened return?", citations)[0]
        assert check.status == "unknown"
        assert check.source_id is None


async def test_policy_checks_do_not_replace_real_order_confirmation_receipt(shop, monkeypatch):
    from app.models.schemas.commerce import CatalogBlock

    service, maker = shop
    await _quoted(service)
    key = await _session_key(maker, 1)
    conversation = _conversation(service, maker, CountingPlanner())
    await conversation.respond(OWNER, 1, key, "重新结算")
    product = await service.port.get_product(OWNER, "ANC-02")

    async def with_candidates(session_id, current, *, owner):
        assert current is not None
        return current.model_copy(
            update={"blocks": [*current.blocks, CatalogBlock(items=[product], total_estimate=1)]}
        )

    calls = 0

    async def context(owner, session_id):
        nonlocal calls
        calls += 1
        # No requirement when the order is authorized; the later projection
        # gains one. A completed order receipt must still remain factual.
        return (
            {"fields": {}} if calls == 1 else {"fields": {}, "policy_requirement": "拆封能否退货？"}
        )

    commit = service.commit_checkout

    async def commit_with_candidates(*args):
        result = await commit(*args)
        return result.model_copy(
            update={"blocks": [*result.blocks, CatalogBlock(items=[product], total_estimate=1)]}
        )

    monkeypatch.setattr(conversation, "contextual_view", with_candidates)
    monkeypatch.setattr(conversation, "_shopping_context", context)
    monkeypatch.setattr(service, "commit_checkout", commit_with_candidates)
    result = await conversation.respond(OWNER, 1, key, "确认下单")
    assert result.ui is not None
    assert result.ui.stage == "awaiting_payment"
    assert result.ui.policy_checks[0].status == "unknown"
    assert "订单已创建且尚未付款" in result.content
