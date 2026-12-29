"""Inventory reservations across expiry, payment settlement and recovery."""

from __future__ import annotations

import asyncio

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.commerce_provider.core import CommerceProviderCore
from app.commerce_provider.errors import ProviderRejectedError
from app.commerce_provider.storage import Database
from app.models.schemas.commerce import CartLineSelection

OWNER = 1


async def make_order(core: CommerceProviderCore, key: str, *, payment: bool = True):
    page = await core.search_products(OWNER, "显示器", page_size=50)
    item = next(entry for entry in page.items if entry.available_quantity >= 2)
    cart = await core.update_cart_lines(
        OWNER, None, None, [CartLineSelection(sku_id=item.sku_id, quantity=1)], f"{key}-cart"
    )
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, f"{key}-quote")
    order = await core.create_order(OWNER, quote.quote_id, f"{key}-order")
    payment_snapshot = (
        await core.create_payment(OWNER, order.order_id, f"{key}-payment") if payment else None
    )
    return item, order, payment_snapshot


async def test_unpaid_order_expires_once_and_recovers_after_restart(core, clock) -> None:
    item, order, payment = await make_order(core, "unpaid")
    assert payment is not None
    assert order.reservation_expires_at == payment.reservation_expires_at
    assert (
        await core.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity - 1

    clock.advance(899)
    assert (await core.get_status(OWNER, payment.payment_id)).status == "awaiting_payment"
    clock.advance(1)
    assert (
        await core.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity
    assert (await core.get_order(OWNER, order.order_id)).status == "expired"
    assert (await core.get_status(OWNER, payment.payment_id)).status == "expired"
    with pytest.raises(ProviderRejectedError):
        await core.mock_pay(OWNER, payment.payment_id, "late-pay")
    assert await core.lookup_operation(OWNER, "late-pay") is None
    # An idempotency replay is a historical receipt, not a new reservation.
    assert (
        await core.create_order(OWNER, order.quote_id, "unpaid-order")
    ).status == "awaiting_payment"

    reopened_db = Database(core.database.path)
    await reopened_db.startup()
    reopened = CommerceProviderCore(reopened_db, VirtualCatalog(), clock=clock)
    for _ in range(2):
        assert (await reopened.get_order(OWNER, order.order_id)).status == "expired"
        assert (
            await reopened.get_product(OWNER, item.sku_id)
        ).available_quantity == item.available_quantity
    cart = await reopened.update_cart_lines(
        OWNER, None, None, [CartLineSelection(sku_id=item.sku_id, quantity=1)], "replacement-cart"
    )
    quote = await reopened.prepare_checkout(OWNER, cart.cart_id, 1, "replacement-quote")
    replacement = await reopened.create_order(OWNER, quote.quote_id, "replacement-order")
    assert replacement.order_id != order.order_id
    assert (
        await reopened.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity - 1


async def test_legacy_unpaid_order_adopts_a_reservation_deadline(core, clock) -> None:
    item, order, payment = await make_order(core, "legacy")
    assert payment is not None

    def remove_reservation(connection) -> None:
        connection.execute("DELETE FROM order_reservations WHERE order_id = ?", (order.order_id,))

    await core.database.write(remove_reservation)
    clock.advance(900)
    assert (await core.get_status(OWNER, payment.payment_id)).status == "expired"
    assert (await core.get_order(OWNER, order.order_id)).status == "expired"
    assert (
        await core.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity


async def test_order_without_payment_expires_and_cannot_create_one(core, clock) -> None:
    item, order, payment = await make_order(core, "no-payment", payment=False)
    assert payment is None
    clock.advance(900)
    assert (await core.get_order(OWNER, order.order_id)).status == "expired"
    with pytest.raises(ProviderRejectedError):
        await core.create_payment(OWNER, order.order_id, "late-payment")
    assert (
        await core.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity


@pytest.mark.parametrize("paid", [True, False])
async def test_processing_holds_stock_until_definitive_settlement(core, clock, paid) -> None:
    item, order, payment = await make_order(core, f"processing-{paid}")
    assert payment is not None and core.faults is not None
    await core.faults.plan(kind="mock_pay", mode="processing_payment", target=payment.payment_id)
    assert (await core.mock_pay(OWNER, payment.payment_id, f"pay-{paid}")).status == "processing"
    clock.advance(1800)
    assert (await core.get_status(OWNER, payment.payment_id)).status == "processing"
    assert (
        await core.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity - 1
    settled = await core.settle_payment(OWNER, payment.payment_id, paid=paid)
    assert settled.status == ("paid" if paid else "failed")
    assert (await core.get_order(OWNER, order.order_id)).status == settled.status
    expected = item.available_quantity - 1 if paid else item.available_quantity
    assert (await core.get_product(OWNER, item.sku_id)).available_quantity == expected
    with pytest.raises(ProviderRejectedError):
        await core.settle_payment(OWNER, payment.payment_id, paid=paid)


async def test_expiry_racing_late_payment_cannot_sell_released_stock(core, clock) -> None:
    item, order, payment = await make_order(core, "race")
    assert payment is not None
    clock.advance(900)
    results = await asyncio.gather(
        core.mock_pay(OWNER, payment.payment_id, "race-pay"),
        core.get_product(OWNER, item.sku_id),
        return_exceptions=True,
    )
    assert isinstance(results[0], ProviderRejectedError)
    assert (await core.get_order(OWNER, order.order_id)).status == "expired"
    assert (
        await core.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity


async def test_refund_before_shipment_releases_inventory_exactly_once(core, clock) -> None:
    item, order, payment = await make_order(core, "refund")
    assert payment is not None
    await core.mock_pay(OWNER, payment.payment_id, "refund-pay")
    await core.refund_order(OWNER, order.order_id, "refund-request")
    clock.advance(1800)
    assert (await core.get_order(OWNER, order.order_id)).status == "refunded"
    await core.refund_order(OWNER, order.order_id, "refund-request-again")
    assert (
        await core.get_product(OWNER, item.sku_id)
    ).available_quantity == item.available_quantity
