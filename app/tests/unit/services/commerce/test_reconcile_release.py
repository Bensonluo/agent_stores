"""Unknown-operation reconciliation: the provider's verdict releases it.

Contract (red until the product changes):

- An operation left "unknown" (the call raised — a timeout, a transport
  failure) stays pending through lookups that are NOT a verdict: a port
  that answers None, a lookup that raises, a receipt that says "unknown".
  That is the existing guarantee (test_unknown_without_provider_receipt_…).
- A receipt that says "not_found" IS a verdict: the provider guarantees the
  key never committed under it. The operation is released.
- A receipt that says "failed" is a verdict too (it ran, it did not
  succeed). The operation is released.
- Where a released operation lands: a refund back onto its real, paid
  order — the visitor may ask again, and the provider still keys one
  refund per order; any other operation onto "failed", as before.

Live background (2026-11-30): three purchases sat on "unknown" with a
refund operation each. The provider had no receipt for any of them and the
orders were still paid — the refund request had queued past the client
timeout and never committed — yet every later turn read "did not advance".
"""

from typing import Any

import pytest

from app.services.commerce.port import ProviderOperationReceipt, ProviderUnknown
from app.services.commerce.service import PurchaseService
from app.tests.unit.services.commerce.test_purchase_workflow import (
    counts,
    quoted,
)
from app.tests.unit.services.commerce.test_purchase_workflow import (
    shop as shop,
)

NOT_FOUND: ProviderOperationReceipt = {"kind": "unknown", "status": "not_found", "data": {}}


async def _paid(service: PurchaseService) -> Any:
    view = await quoted(service)
    ordered = await service.commit_checkout(1, view.purchase_id, expected_version=view.version)
    return await service.mock_pay(1, view.purchase_id, expected_version=ordered.version)


def _port(service: PurchaseService) -> Any:
    return service.port


class TestNotFoundReleases:
    async def test_a_refund_that_never_committed_is_released_back_onto_paid(self, shop) -> None:
        """The live case: the refund call raised, the provider never committed
        it, the order is still paid. One status read releases the purchase
        onto "paid" — the truth — instead of "unknown" for good."""
        service, port, m, _ = shop
        paid = await _paid(service)

        async def timed_out(*args: Any, **kwargs: Any) -> Any:
            raise ProviderUnknown("模拟业务结果未确认")

        port.refund_order = timed_out  # type: ignore[method-assign]
        stuck = await service.refund(1, paid.purchase_id, paid.version)
        assert stuck.stage == "unknown"

        port.lookup_operation = lambda *a, **k: _coro(NOT_FOUND)  # type: ignore[assignment]
        released = await service.status(1, paid.purchase_id)

        assert released.stage == "paid"
        assert "未执行" in next(b for b in released.blocks if b.type == "status").message
        assert next(b for b in released.blocks if b.type == "payment").order_id == paid_order(paid)

    async def test_the_released_refund_can_be_asked_for_again(self, shop) -> None:
        """Released means released: a second refund attempt dispatches, and
        the provider's one-refund-per-order key still holds."""
        service, port, m, _ = shop
        paid = await _paid(service)
        real_refund, real_lookup = port.refund_order, port.lookup_operation

        async def timed_out(*args: Any, **kwargs: Any) -> Any:
            raise ProviderUnknown("模拟业务结果未确认")

        port.refund_order = timed_out  # type: ignore[method-assign]
        stuck = await service.refund(1, paid.purchase_id, paid.version)
        port.lookup_operation = lambda *a, **k: _coro(NOT_FOUND)  # type: ignore[assignment]
        released = await service.status(1, stuck.purchase_id)
        assert released.stage == "paid"

        port.refund_order, port.lookup_operation = real_refund, real_lookup  # type: ignore[method-assign]
        refunded = await service.refund(1, released.purchase_id, released.version)
        assert refunded.stage == "refunded"
        assert paid_order(refunded) == paid_order(paid)  # the same, one order
        # And asking yet again replays the durable result, no third attempt.
        again = await service.refund(1, released.purchase_id, refunded.version)
        assert again.stage == "refunded"

    async def test_a_released_order_lands_on_failed_as_before(self, shop) -> None:
        """Not every operation is a refund: a released order creation lands
        on "failed", where the existing flows already continue from."""
        service, port, m, _ = shop
        view = await quoted(service)

        async def timed_out(*args: Any, **kwargs: Any) -> Any:
            raise ProviderUnknown("模拟业务结果未确认")

        port.create_order = timed_out  # type: ignore[method-assign]
        stuck = await service.commit_checkout(1, view.purchase_id, expected_version=view.version)
        assert stuck.stage == "unknown"

        port.lookup_operation = lambda *a, **k: _coro(NOT_FOUND)  # type: ignore[assignment]
        released = await service.status(1, view.purchase_id)
        assert released.stage == "failed"
        assert await counts(m) == {"order": 0, "payment": 0}

    async def test_a_failed_verdict_releases_too(self, shop) -> None:
        service, port, _m, _ = shop
        paid = await _paid(service)

        async def timed_out(*args: Any, **kwargs: Any) -> Any:
            raise ProviderUnknown("模拟业务结果未确认")

        port.refund_order = timed_out  # type: ignore[method-assign]
        stuck = await service.refund(1, paid.purchase_id, paid.version)

        port.lookup_operation = lambda *a, **k: _coro(  # type: ignore[assignment]
            {"kind": "refund", "status": "failed", "data": {}}
        )
        released = await service.status(1, stuck.purchase_id)
        assert released.stage == "paid"
        assert "未成功" in next(b for b in released.blocks if b.type == "status").message


class TestNonVerdictsKeepPending:
    """The existing guarantee, pinned beside the new one so they cannot drift
    apart: only the provider's word releases."""

    @pytest.mark.parametrize("answer", ["none", "raises", "unknown"])
    async def test_a_lookup_that_is_not_a_verdict_keeps_unknown(self, shop, answer) -> None:
        service, port, m, _ = shop
        paid = await _paid(service)

        async def timed_out(*args: Any, **kwargs: Any) -> Any:
            raise ProviderUnknown("模拟业务结果未确认")

        port.refund_order = timed_out  # type: ignore[method-assign]
        stuck = await service.refund(1, paid.purchase_id, paid.version)

        if answer == "none":
            port.lookup_operation = lambda *a, **k: _coro(None)  # type: ignore[assignment]
        elif answer == "raises":

            async def broken(*a: Any, **k: Any) -> Any:
                raise ProviderUnknown("lookup failed")

            port.lookup_operation = broken  # type: ignore[method-assign]
        else:
            port.lookup_operation = lambda *a, **k: _coro(  # type: ignore[assignment]
                {"kind": "refund", "status": "unknown", "data": {}}
            )

        for _ in range(3):
            assert (await service.status(1, stuck.purchase_id)).stage == "unknown"
            # Never resubmits: a fresh refund replays the pending state.
            assert (await service.refund(1, stuck.purchase_id, stuck.version)).stage == "unknown"
        assert await counts(m) == {"order": 1, "payment": 1}

    async def test_unknown_without_provider_receipt_never_resubmits_still_holds(self, shop) -> None:
        """The pre-existing contract, verbatim, on the order flow."""
        service, port, m, _ = shop
        view = await quoted(service)
        confirmed = view.version
        calls = 0

        async def unknown(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise ProviderUnknown("No authoritative receipt yet")

        port.create_order = unknown  # type: ignore[method-assign]
        view = await service.commit_checkout(1, view.purchase_id, expected_version=confirmed)
        for _ in range(3):
            assert (await service.status(1, view.purchase_id)).stage == "unknown"
        assert calls == 1 and await counts(m) == {"order": 0, "payment": 0}


def paid_order(view: Any) -> str:
    return next(b for b in view.blocks if b.type == "payment").order_id


def _coro(value: Any) -> Any:
    async def _inner() -> Any:
        return value

    return _inner()
