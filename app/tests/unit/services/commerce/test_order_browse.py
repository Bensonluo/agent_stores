"""Browsing an existing order must preserve fresh provider catalog results."""

import pytest

from app.core.exceptions import ConflictError
from app.tests.unit.services.commerce.test_purchase_workflow import quoted
from app.tests.unit.services.commerce.test_purchase_workflow import shop as shop


@pytest.mark.parametrize("paid", [False, True])
async def test_search_after_order_keeps_catalog_and_order_unchanged(shop, paid):
    service, _, _, _ = shop
    view = await quoted(service)
    ordered = await service.commit_checkout(1, view.purchase_id, view.version)
    if paid:
        ordered = await service.mock_pay(1, ordered.purchase_id, ordered.version)
    before = await service.status(1, ordered.purchase_id)
    search = await service.search(1, ordered.purchase_id, "耳机")
    page = next(block for block in search.blocks if block.type == "catalog")
    assert page.items
    after = await service.status(1, ordered.purchase_id)
    assert before == after
    assert not any(block.type == "catalog" for block in after.blocks)


async def test_new_shopping_keeps_previous_unpaid_order_and_exact_payment(shop):
    service, _, _, _ = shop
    initial = await quoted(service)
    old = await service.commit_checkout(1, initial.purchase_id, initial.version)
    assert old.stage == "awaiting_payment" and old.approval is not None
    fresh = await service.start_after_unpaid(1, old.purchase_id, old.version)
    assert fresh.stage == "shopping" and fresh.purchase_id != old.purchase_id
    again = await service.status(1, old.purchase_id)
    assert again.stage == "awaiting_payment" and again.approval == old.approval
    with pytest.raises(ConflictError):
        await service.mock_pay(1, old.purchase_id, old.version)
    paid = await service.mock_pay(1, old.purchase_id, old.version, allow_inactive=True)
    assert paid.stage == "paid"
    assert (await service.active(1)).purchase_id == fresh.purchase_id
    assert (await service.status(1, fresh.purchase_id)).stage == "shopping"


async def test_new_cart_creation_is_atomic_when_repeated(shop):
    import asyncio

    service, _, _, _ = shop
    initial = await quoted(service)
    old = await service.commit_checkout(1, initial.purchase_id, initial.version)
    results = await asyncio.gather(
        service.start_after_unpaid(1, old.purchase_id, old.version),
        service.start_after_unpaid(1, old.purchase_id, old.version),
        return_exceptions=True,
    )
    created = [result for result in results if not isinstance(result, BaseException)]
    assert len(created) == 1
    assert sum(isinstance(result, ConflictError) for result in results) == 1
    assert (await service.active(1)).purchase_id == created[0].purchase_id
    assert (await service.status(1, old.purchase_id)).stage == "awaiting_payment"
