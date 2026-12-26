"""Durable core semantics: carts, quotes, orders, payments, receipts, faults."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.commerce_provider.core import CommerceProviderCore
from app.commerce_provider.errors import (
    ProviderConflictError,
    ProviderNotFoundError,
    ProviderRejectedError,
    ProviderUnknownError,
)
from app.commerce_provider.faults import FaultController
from app.commerce_provider.storage import Database
from app.models.schemas.commerce import CartLineSelection, CatalogFilters

OWNER = 1


def _selections(core: CommerceProviderCore, count: int = 1) -> list[CartLineSelection]:
    page = core.catalog.search(query="显示器", page_size=50)
    usable = [item for item in page.items if item.available_quantity >= 1]
    assert len(usable) >= count
    return [CartLineSelection(sku_id=usable[index].sku_id, quantity=1) for index in range(count)]


async def _purchased_cart(
    core: CommerceProviderCore, selections: list[CartLineSelection], request_key: str
):
    return await core.update_cart_lines(OWNER, None, None, selections, request_key)


async def test_full_purchase_flow(core: CommerceProviderCore) -> None:
    selections = _selections(core, count=2)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    assert cart.cart_version == 1
    assert len(cart.lines) == 2
    assert cart.subtotal_minor == sum(line.subtotal_minor for line in cart.lines)

    updated = await core.update_cart_lines(OWNER, cart.cart_id, 1, selections[:1], "cart-2")
    assert updated.cart_version == 2
    assert len(updated.lines) == 1

    stored = await core.get_cart(OWNER, cart.cart_id)
    assert stored == updated

    quote = await core.prepare_checkout(OWNER, cart.cart_id, 2, "quote-1")
    assert quote.cart_id == cart.cart_id
    assert quote.lines == updated.lines
    assert quote.total_minor == updated.subtotal_minor + quote.shipping_minor

    order = await core.create_order(OWNER, quote.quote_id, "order-1")
    assert order.status == "awaiting_payment"
    assert order.total_minor == quote.total_minor

    with pytest.raises(ProviderRejectedError, match="已被使用"):
        await core.create_order(OWNER, quote.quote_id, "order-2")
    with pytest.raises(ProviderRejectedError, match="已下单"):
        await core.update_cart_lines(OWNER, cart.cart_id, 3, selections[:1], "cart-3")

    payment = await core.create_payment(OWNER, order.order_id, "pay-1")
    assert payment.status == "awaiting_payment"
    assert payment.total_minor == order.total_minor
    with pytest.raises(ProviderRejectedError, match="已有付款记录"):
        await core.create_payment(OWNER, order.order_id, "pay-again")

    paid = await core.mock_pay(OWNER, payment.payment_id, "pay-2")
    assert paid.status == "paid"
    assert (await core.get_order(OWNER, order.order_id)).status == "paid"
    assert (await core.get_status(OWNER, payment.payment_id)).status == "paid"


async def test_guest_demo_low_value_quote_has_no_generic_shipping_fee(
    core: CommerceProviderCore,
) -> None:
    cable_id = "SKU-00012288"
    product = await core.get_product(OWNER, cable_id)
    assert product.unit_price_minor == 3200
    cart = await core.update_cart_lines(
        OWNER, None, None, [CartLineSelection(sku_id=cable_id, quantity=1)], "cable-cart"
    )
    quote = await core.prepare_checkout(OWNER, cart.cart_id, cart.cart_version, "cable-quote")
    assert quote.subtotal_minor == 3200
    assert quote.shipping_minor == 0
    assert quote.total_minor == 3200


async def test_extended_monitor_sku_survives_purchase_and_restart(
    core: CommerceProviderCore,
) -> None:
    page = await core.search_products(
        OWNER, "显示器", filters=CatalogFilters(attributes={"分辨率": ["4K"], "面板": ["IPS"]})
    )
    item = page.items[0]
    cart = await core.update_cart_lines(
        OWNER, None, None, [CartLineSelection(sku_id=item.sku_id, quantity=1)], "extra-cart"
    )
    quote = await core.prepare_checkout(OWNER, cart.cart_id, cart.cart_version, "extra-quote")
    order = await core.create_order(OWNER, quote.quote_id, "extra-order")
    reopened = CommerceProviderCore(
        Database(core.database.path), VirtualCatalog(), clock=core.clock
    )
    product = await reopened.get_product(OWNER, item.sku_id)
    assert product.attributes == item.attributes
    assert product.unit_price_minor == item.unit_price_minor
    assert product.available_quantity == item.available_quantity - 1
    assert (await reopened.get_order(OWNER, order.order_id)).order_id == order.order_id


async def test_paid_and_refunded_payments_cannot_be_reopened(core: CommerceProviderCore) -> None:
    cart = await _purchased_cart(core, _selections(core), "cart-1")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    order = await core.create_order(OWNER, quote.quote_id, "order-1")
    payment = await core.create_payment(OWNER, order.order_id, "payment-1")
    paid = await core.mock_pay(OWNER, payment.payment_id, "pay-1")

    assert core.faults is not None
    await core.faults.plan(kind="mock_pay", mode="processing_payment", target=payment.payment_id)
    assert await core.mock_pay(OWNER, payment.payment_id, "pay-again") == paid
    assert (await core.get_order(OWNER, order.order_id)).status == "paid"

    refund = await core.refund_order(OWNER, order.order_id, "refund-1")
    assert refund.status == "refunded"
    # A replay returns the historical receipt, not the current payment state.
    assert await core.mock_pay(OWNER, payment.payment_id, "pay-1") == paid
    with pytest.raises(ProviderRejectedError):
        await core.mock_pay(OWNER, payment.payment_id, "pay-after-refund")
    assert await core.lookup_operation(OWNER, "pay-after-refund") is None
    assert (await core.get_status(OWNER, payment.payment_id)).status == "refunded"
    assert (await core.get_order(OWNER, order.order_id)).status == "refunded"
    assert await core.refund_order(OWNER, order.order_id, "refund-2") == refund


async def test_update_cart_enforces_versions_and_clears_lines(
    core: CommerceProviderCore,
) -> None:
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    with pytest.raises(ProviderRejectedError, match="版本变化"):
        await core.update_cart_lines(OWNER, cart.cart_id, 99, selections, "cart-2")
    with pytest.raises(ProviderRejectedError, match="版本变化"):
        await core.update_cart_lines(OWNER, cart.cart_id, None, selections, "cart-3")

    cleared = await core.update_cart_lines(OWNER, cart.cart_id, 1, [], "cart-4")
    assert cleared.lines == []
    assert cleared.subtotal_minor == 0
    assert cleared.cart_version == 2
    with pytest.raises(ProviderRejectedError, match="为空"):
        await core.prepare_checkout(OWNER, cart.cart_id, 2, "quote-1")


async def test_update_cart_rejects_duplicates_and_unknown_skus(
    core: CommerceProviderCore,
) -> None:
    selection = _selections(core, count=1)[0]
    with pytest.raises(ProviderRejectedError, match="重复"):
        await core.update_cart_lines(OWNER, None, None, [selection, selection], "cart-1")
    with pytest.raises(ProviderNotFoundError, match="商品不存在"):
        await core.update_cart_lines(
            OWNER,
            None,
            None,
            [CartLineSelection(sku_id="SKU-does-not-exist", quantity=1)],
            "cart-2",
        )


async def test_purchase_caps_and_stock_are_enforced(core: CommerceProviderCore) -> None:
    item = None
    token = None
    for _ in range(5):
        page = core.catalog.search(query="显示器", page_size=50, page_token=token)
        item = next(
            (
                entry
                for entry in page.items
                if entry.max_order_quantity
                <= entry.available_quantity
                < 2 * entry.max_order_quantity
            ),
            None,
        )
        if item is not None:
            break
        token = page.next_page_token
        if token is None:
            break
    assert item is not None, "expected a monitor whose stock fits exactly one order lot"
    with pytest.raises(ProviderRejectedError, match="限购"):
        await core.update_cart_lines(
            OWNER,
            None,
            None,
            [CartLineSelection(sku_id=item.sku_id, quantity=item.max_order_quantity + 1)],
            "cart-1",
        )

    cart = await core.update_cart_lines(
        OWNER,
        None,
        None,
        [CartLineSelection(sku_id=item.sku_id, quantity=item.max_order_quantity)],
        "cart-2",
    )
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    order = await core.create_order(OWNER, quote.quote_id, "order-1")

    remaining = await core.get_product(OWNER, item.sku_id)
    assert remaining.available_quantity == item.available_quantity - item.max_order_quantity

    # Exhaust the stock: the same lot can no longer be bought again.
    with pytest.raises(ProviderRejectedError, match="库存不足"):
        second_cart = await core.update_cart_lines(
            OWNER,
            None,
            None,
            [CartLineSelection(sku_id=item.sku_id, quantity=item.max_order_quantity)],
            "cart-3",
        )
        second_quote = await core.prepare_checkout(OWNER, second_cart.cart_id, 1, "quote-2")
        await core.create_order(OWNER, second_quote.quote_id, "order-2")
    assert (await core.get_order(OWNER, order.order_id)).status == "awaiting_payment"


async def test_search_tracks_stock_changes_from_another_provider(
    core: CommerceProviderCore, clock
) -> None:
    filters = CatalogFilters(in_stock=False)
    before = await core.search_products(OWNER, "显示器", filters=filters, page_size=50)
    item = next(entry for entry in before.items if entry.available_quantity >= 3)
    writer_db = Database(core.database.path)
    writer = CommerceProviderCore(
        writer_db,
        VirtualCatalog(),
        clock=clock,
        faults=FaultController(writer_db, enabled=True),
    )
    await writer.search_products(OWNER, "显示器", filters=filters, page_size=50)

    cart = await writer.update_cart_lines(
        OWNER,
        None,
        None,
        [CartLineSelection(sku_id=item.sku_id, quantity=1)],
        "shared-cart",
    )
    quote = await writer.prepare_checkout(OWNER, cart.cart_id, 1, "shared-quote")
    assert writer.faults is not None
    await writer.faults.plan(kind="create_order", mode="unknown_after_commit")
    with pytest.raises(ProviderUnknownError):
        await writer.create_order(OWNER, quote.quote_id, "shared-order")

    receipt = await writer.lookup_operation(OWNER, "shared-order")
    assert receipt is not None
    order_id = receipt["result"]["order_id"]
    replay = await writer.create_order(OWNER, quote.quote_id, "shared-order")
    assert replay.order_id == order_id

    for provider in (core, writer):
        page = await provider.search_products(OWNER, "显示器", filters=filters, page_size=50)
        observed = next(entry for entry in page.items if entry.sku_id == item.sku_id)
        assert observed.available_quantity == item.available_quantity - 1
        assert (await provider.get_product(OWNER, item.sku_id)).available_quantity == (
            item.available_quantity - 1
        )

    reopened_db = Database(core.database.path)
    await reopened_db.startup()
    reopened = CommerceProviderCore(reopened_db, VirtualCatalog(), clock=clock)
    page = await reopened.search_products(OWNER, "显示器", filters=filters, page_size=50)
    assert (
        next(entry for entry in page.items if entry.sku_id == item.sku_id).available_quantity
        == item.available_quantity - 1
    )

    def adjust(connection) -> None:
        connection.execute(
            "UPDATE stock_deltas SET delta = ? WHERE sku_id = ? AND order_id = ?",
            (-item.available_quantity, item.sku_id, order_id),
        )

    await writer_db.write(adjust)
    page = await core.search_products(OWNER, "显示器", filters=filters, page_size=50)
    assert (
        next(entry for entry in page.items if entry.sku_id == item.sku_id).available_quantity == 0
    )
    in_stock = await core.search_products(OWNER, "显示器", page_size=50)
    assert item.sku_id not in {entry.sku_id for entry in in_stock.items}

    def restore(connection) -> None:
        connection.execute(
            "DELETE FROM stock_deltas WHERE sku_id = ? AND order_id = ?",
            (item.sku_id, order_id),
        )

    await writer_db.write(restore)
    page = await core.search_products(OWNER, "显示器", filters=filters, page_size=50)
    assert (
        next(entry for entry in page.items if entry.sku_id == item.sku_id).available_quantity
        == item.available_quantity
    )


async def test_existing_stock_ledger_remains_searchable_after_upgrade(
    core: CommerceProviderCore, clock
) -> None:
    filters = CatalogFilters(in_stock=False)
    page = await core.search_products(OWNER, "显示器", filters=filters, page_size=50)
    item = next(entry for entry in page.items if entry.available_quantity >= 2)
    selection = [CartLineSelection(sku_id=item.sku_id, quantity=1)]
    cart = await core.update_cart_lines(OWNER, None, None, selection, "legacy-cart")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "legacy-quote")
    await core.create_order(OWNER, quote.quote_id, "legacy-order")

    def remove_new_schema(connection) -> None:
        for event in ("insert", "update", "delete"):
            connection.execute(f"DROP TRIGGER stock_deltas_{event}_generation")
        connection.execute("DROP TABLE stock_generation")

    await core.database.write(remove_new_schema)
    await core.database.startup()
    reader = CommerceProviderCore(Database(core.database.path), VirtualCatalog(), clock=clock)
    page = await reader.search_products(OWNER, "显示器", filters=filters, page_size=50)
    assert (
        next(entry for entry in page.items if entry.sku_id == item.sku_id).available_quantity
        == item.available_quantity - 1
    )

    cart = await core.update_cart_lines(OWNER, None, None, selection, "new-cart")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "new-quote")
    await core.create_order(OWNER, quote.quote_id, "new-order")
    page = await reader.search_products(OWNER, "显示器", filters=filters, page_size=50)
    assert (
        next(entry for entry in page.items if entry.sku_id == item.sku_id).available_quantity
        == item.available_quantity - 2
    )


async def test_quote_expiry_and_uniqueness(core: CommerceProviderCore, clock) -> None:
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    replay = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-2")
    assert replay.model_dump() == quote.model_dump()

    clock.advance(301)
    with pytest.raises(ProviderRejectedError, match="已过期"):
        await core.create_order(OWNER, quote.quote_id, "order-1")

    # After expiry a fresh quote is allowed for the still-current cart version.
    fresh = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-3")
    assert fresh.quote_id != quote.quote_id


async def test_price_drift_invalidates_stale_carts(core: CommerceProviderCore) -> None:
    """Carts whose stored price no longer matches cannot be quoted."""

    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")

    def tamper(connection) -> None:
        connection.execute(
            "UPDATE cart_lines SET unit_price_minor = 1 WHERE cart_id = ?", (cart.cart_id,)
        )

    await core.database.write(tamper)
    with pytest.raises(ProviderRejectedError, match="价格变化"):
        await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")


async def test_idempotency_replay_and_conflict(core: CommerceProviderCore) -> None:
    selections = _selections(core, count=1)
    first = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    replay = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    assert replay == first

    with pytest.raises(ProviderConflictError):
        await core.update_cart_lines(
            OWNER,
            None,
            None,
            [CartLineSelection(sku_id=selections[0].sku_id, quantity=2)],
            "cart-1",
        )

    receipt = await core.lookup_operation(OWNER, "cart-1")
    assert receipt is not None
    assert receipt["kind"] == "update_cart_lines"
    assert receipt["status"] == "completed"
    assert receipt["result"]["cart_id"] == first.cart_id

    assert await core.lookup_operation(OWNER, "missing-key") is None
    assert await core.lookup_operation(2, "cart-1") is None


async def test_owner_isolation_on_reads(core: CommerceProviderCore) -> None:
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    with pytest.raises(ProviderNotFoundError):
        await core.get_cart(2, cart.cart_id)
    with pytest.raises(ProviderRejectedError):
        await core.search_products(0, "显示器")
    with pytest.raises(ProviderRejectedError):
        await core.get_product(-1, selections[0].sku_id)


async def test_state_survives_reopen(tmp_path: Path, clock, core: CommerceProviderCore) -> None:
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    order = await core.create_order(OWNER, quote.quote_id, "order-1")
    payment = await core.create_payment(OWNER, order.order_id, "pay-1")
    await core.mock_pay(OWNER, payment.payment_id, "pay-2")

    database = Database(str(tmp_path / "provider.sqlite3"))
    await database.startup()
    reopened = CommerceProviderCore(
        database, VirtualCatalog(), clock=clock, faults=FaultController(database, enabled=True)
    )

    assert (await reopened.get_order(OWNER, order.order_id)).status == "paid"
    assert (await reopened.get_status(OWNER, payment.payment_id)).status == "paid"
    reopened_cart = await reopened.get_cart(OWNER, cart.cart_id)
    assert reopened_cart.cart_version == 2  # order creation bumped it
    receipt = await reopened.lookup_operation(OWNER, "order-1")
    assert receipt is not None
    assert receipt["result"]["order_id"] == order.order_id
    with pytest.raises(ProviderRejectedError, match="已被使用"):
        await reopened.create_order(OWNER, quote.quote_id, "order-late")


async def test_fault_reject_is_not_committed(core: CommerceProviderCore) -> None:
    assert core.faults is not None
    await core.faults.plan(kind="create_order", mode="reject")
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    with pytest.raises(ProviderRejectedError, match="明确拒绝"):
        await core.create_order(OWNER, quote.quote_id, "order-1")
    assert await core.lookup_operation(OWNER, "order-1") is None
    # The fault was consumed; retrying the same key succeeds.
    order = await core.create_order(OWNER, quote.quote_id, "order-1")
    assert order.status == "awaiting_payment"


async def test_fault_unknown_after_commit_leaves_reconcilable_receipt(
    core: CommerceProviderCore,
) -> None:
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    assert core.faults is not None
    original_stock = (await core.get_product(OWNER, selections[0].sku_id)).available_quantity
    await core.faults.plan(kind="create_order", mode="unknown_after_commit")
    with pytest.raises(ProviderUnknownError):
        await core.create_order(OWNER, quote.quote_id, "order-1")

    assert (
        await core.get_product(OWNER, selections[0].sku_id)
    ).available_quantity == original_stock - 1

    receipt = await core.lookup_operation(OWNER, "order-1")
    assert receipt is not None
    assert receipt["status"] == "completed"
    order_id = receipt["result"]["order_id"]
    assert (await core.get_order(OWNER, order_id)).status == "awaiting_payment"

    # Replaying the same request key returns the committed receipt.
    replay = await core.create_order(OWNER, quote.quote_id, "order-1")
    assert replay.order_id == order_id


async def test_fault_processing_payment_and_settlement(
    core: CommerceProviderCore,
) -> None:
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    order = await core.create_order(OWNER, quote.quote_id, "order-1")
    payment = await core.create_payment(OWNER, order.order_id, "pay-1")

    assert core.faults is not None
    await core.faults.plan(kind="mock_pay", mode="processing_payment", target=payment.payment_id)
    processing = await core.mock_pay(OWNER, payment.payment_id, "pay-2")
    assert processing.status == "processing"
    assert (await core.get_order(OWNER, order.order_id)).status == "processing"
    with pytest.raises(ProviderRejectedError, match="处理中"):
        await core.mock_pay(OWNER, payment.payment_id, "pay-3")

    settled = await core.settle_payment(OWNER, payment.payment_id, paid=True)
    assert settled.status == "paid"
    assert (await core.get_order(OWNER, order.order_id)).status == "paid"
    with pytest.raises(ProviderRejectedError, match="结算"):
        await core.settle_payment(OWNER, payment.payment_id, paid=False)


async def test_settle_failed_payment_marks_order_failed(
    core: CommerceProviderCore,
) -> None:
    selections = _selections(core, count=1)
    cart = await core.update_cart_lines(OWNER, None, None, selections, "cart-1")
    quote = await core.prepare_checkout(OWNER, cart.cart_id, 1, "quote-1")
    order = await core.create_order(OWNER, quote.quote_id, "order-1")
    payment = await core.create_payment(OWNER, order.order_id, "pay-1")
    assert core.faults is not None
    await core.faults.plan(kind="mock_pay", mode="processing_payment")
    assert (await core.mock_pay(OWNER, payment.payment_id, "pay-2")).status == "processing"

    failed = await core.settle_payment(OWNER, payment.payment_id, paid=False)
    assert failed.status == "failed"
    assert (await core.get_order(OWNER, order.order_id)).status == "failed"


async def test_disabled_fault_controller_is_inert(tmp_path: Path) -> None:
    database = Database(str(tmp_path / "provider.sqlite3"))
    await database.startup()
    controller = FaultController(database, enabled=False)
    with pytest.raises(ProviderRejectedError):
        await controller.plan(kind="create_order", mode="reject")
    assert await controller.consume("create_order", None) is None
