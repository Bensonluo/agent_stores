"""Buyers can change their minds without approving a stale quote or placing an order."""

import pytest

from app.core.exceptions import ConflictError, NotFoundError, ValidationError
from app.models.schemas.commerce import CartLineSelection
from app.services.commerce.bundles import BudgetError
from app.services.commerce.port import ProviderRejected
from app.services.commerce.supply import supply_scope
from app.tests.e2e.purpose_eval import OFFERS, store
from app.tests.unit.services.commerce.test_purchase_workflow import (
    counts,
    operations,
    quoted,
)
from app.tests.unit.services.commerce.test_purchase_workflow import shop as shop


def cart(view):
    return next(block.cart for block in view.blocks if block.type == "cart")


async def test_change_invalidates_quote_and_both_stale_and_duplicate_edits(shop):
    service, _, db, _ = shop
    original = await quoted(service)
    pid = original.purchase_id
    changed = await service.edit_cart_line(1, pid, original.version, "ANC-02", 1)
    assert changed.stage == "cart" and not changed.approval
    assert {line.sku_id: line.quantity for line in cart(changed).lines} == {
        "ANC-02": 1,
        "MAT-03": 1,
    }
    assert not any(block.type == "quote" for block in changed.blocks)
    with pytest.raises(ConflictError):
        await service.edit_cart_line(1, pid, original.version, "ANC-02", 0)
    with pytest.raises(ConflictError):
        await service.commit_checkout(1, pid, original.version)
    fresh = await service.prepare_checkout(1, pid, changed.version)
    assert fresh.approval.total_minor == cart(changed).subtotal_minor
    assert fresh.approval.total_minor < original.approval.total_minor
    assert await operations(db, "update_cart") == 2
    assert await counts(db) == {"order": 0, "payment": 0}


async def test_edit_requires_current_line_and_unordered_cart(shop):
    service, _, db, _ = shop
    view = await quoted(service)
    pid = view.purchase_id
    with pytest.raises(NotFoundError):
        await service.clear_cart(2, pid, view.version)
    for sku, qty in [("ANC-02", -1), ("ANC-02", False), ("ANC-02", 2), ("MOU-02", 0)]:
        with pytest.raises(ValidationError):
            await service.edit_cart_line(1, pid, view.version, sku, qty)
    order = await service.commit_checkout(1, pid, view.version)
    assert order.stage == "awaiting_payment"
    with pytest.raises(ConflictError):
        await service.clear_cart(1, pid, order.version)
    with pytest.raises(ConflictError):
        await service.edit_cart_line(1, pid, order.version, "ANC-02", 0)
    assert await operations(db, "update_cart") == 1


async def test_increase_checks_stock_budget_and_scope_before_write(shop):
    service, _, db, _ = shop
    view = await quoted(service)
    pid = view.purchase_id
    context = {
        "budget_minor": cart(view).subtotal_minor,
        "fields": {
            "budget": {"source": "explicit"},
            "budget_scope": {"source": "explicit", "value": "cart"},
        },
    }
    with pytest.raises(BudgetError):
        await service.edit_cart_line(1, pid, view.version, "ANC-02", 3, shopping_context=context)
    with pytest.raises(ValidationError, match="库存"):
        await service.edit_cart_line(1, pid, view.version, "ANC-02", 999)
    with supply_scope("merchant"), pytest.raises(ValidationError, match="货源"):
        await service.edit_cart_line(1, pid, view.version, "ANC-02", 3)
    assert await operations(db, "update_cart") == 1
    changed = await service.edit_cart_line(1, pid, view.version, "ANC-02", 3)
    assert cart(changed).lines[0].quantity == 3


async def test_clear_reconciles_lost_receipt_once_and_allows_shopping_again(shop):
    service, port, db, _ = shop
    view = await quoted(service)
    pid = view.purchase_id
    port.fail_next("update_cart")
    pending = await service.clear_cart(1, pid, view.version)
    assert pending.stage == "unknown"
    with pytest.raises(ConflictError):
        await service.clear_cart(1, pid, pending.version)
    empty = await service.status(1, pid)
    assert empty.stage == "shopping" and not empty.approval
    assert not any(b.type in {"cart", "quote"} for b in empty.blocks)
    assert not (await port.get_cart(1, cart(view).cart_id)).lines
    with pytest.raises(ConflictError):
        await service.prepare_checkout(1, pid, empty.version)
    with pytest.raises(ProviderRejected):
        await port.prepare_checkout(1, cart(view).cart_id, cart(view).cart_version + 1, "empty")
    assert await operations(db, "update_cart") == 2
    again = await service.update_cart_lines(
        1, pid, [CartLineSelection(sku_id="MAT-03", quantity=1)], empty.version
    )
    assert again.stage == "cart" and len(cart(again).lines) == 1


@pytest.mark.parametrize("both", [False, True])
async def test_unlisted_goods_can_be_removed_from_provider_after_switch(tmp_path, both):
    async with store(False, tmp_path, OFFERS) as env:
        service = env.purchases
        a, b = OFFERS[0][0], OFFERS[1][0]
        pid = (await service.start(1)).purchase_id
        view = await service.update_cart_lines(
            1, pid, [CartLineSelection(sku_id=k, quantity=1) for k in (a, b)], 0
        )
        with supply_scope("merchant"):
            view = await service.edit_cart_line(1, pid, view.version, a, 2)
            assert cart(view).lines[0].quantity == 2
        await env.core.database.write(
            lambda db: db.execute(
                "UPDATE merchant_products SET listed=0 WHERE sku_id IN (?, ?)",
                (a, b if both else a),
            )
        )
        with supply_scope("virtual"):
            first = await service.edit_cart_line(1, pid, view.version, a, 0)
            if both:
                assert first.stage == "failed" and len(cart(first).lines) == 2
                empty = await service.clear_cart(1, pid, first.version)
            else:
                assert [line.sku_id for line in cart(first).lines] == [b]
                empty = await service.edit_cart_line(1, pid, first.version, b, 0)
        assert empty.stage == "shopping" and not empty.approval
        assert not (await env.core.get_cart(1, cart(view).cart_id)).lines
