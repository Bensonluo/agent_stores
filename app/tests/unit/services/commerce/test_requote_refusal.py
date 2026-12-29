"""Only the owner of a definitively refused order can ask to reprice its saved cart."""

import pytest

from app.core.exceptions import ConflictError, NotFoundError
from app.services.commerce.conversation import staged_transaction_step
from app.services.commerce.port import ProviderRejected, ProviderUnknown
from app.tests.e2e.transaction_eval import CASES, trial
from app.tests.unit.services.commerce.test_purchase_workflow import (
    counts,
    operations,
    quoted,
)
from app.tests.unit.services.commerce.test_purchase_workflow import (
    shop as shop,
)


@pytest.mark.parametrize("case", CASES)
async def test_guest_recovery_has_one_payment_and_one_stock_debit(tmp_path, case):
    result = await trial(case, False, tmp_path)
    assert result["response"]["status"] == "success"
    assert result["response"]["metadata"]["final_state"] == result["case"]["expected_state"]
    assert (
        result["ledger"]["paid"] == result["ledger"]["orders"] == result["ledger"]["payments"] == 1
    )
    assert result["ledger"]["delta"] == -1
    assert result["calls"] is None


@pytest.mark.parametrize(
    "message",
    [
        "确认",
        "确认下单",
        "确认模拟付款",
        "结算",
        "不要重新结算",
        "重新结算并付款",
        "先等一下",
        "看一下订单状态",
    ],
)
def test_ambiguous_or_non_refresh_does_not_restart(message):
    assert staged_transaction_step(message, "failed") is None


async def test_reprice_after_refusal_needs_explicit_approval_again(shop, monkeypatch):
    service, port, maker, _ = shop
    shown = await quoted(service)

    async def reject(*args, **kwargs):
        raise ProviderRejected("暂时售罄")

    with monkeypatch.context() as replaced:
        replaced.setattr(port, "create_order", reject)
        failed = await service.commit_checkout(1, shown.purchase_id, shown.version)
    assert failed.stage == "failed"
    with pytest.raises(NotFoundError):
        await service.requote_rejected_order(2, shown.purchase_id, failed.version)
    with pytest.raises(ConflictError):
        await service.requote_rejected_order(1, shown.purchase_id, shown.version)
    assert await operations(maker, "update_cart") == 1
    assert staged_transaction_step("请重新结算当前购物车，先不下单", "failed") == "checkout"
    fresh = await service.requote_rejected_order(1, shown.purchase_id, failed.version)
    assert fresh.stage == "quoted"
    assert fresh.approval.generation > shown.approval.generation
    assert fresh.approval.quote_hash != shown.approval.quote_hash
    assert fresh.approval.lines == shown.approval.lines
    with pytest.raises(ConflictError):
        await service.commit_checkout(1, shown.purchase_id, shown.version)
    assert await counts(maker) == {"order": 0, "payment": 0}
    order = await service.commit_checkout(1, fresh.purchase_id, fresh.version)
    assert order.stage == "awaiting_payment"
    with pytest.raises(ConflictError):
        await service.requote_rejected_order(1, order.purchase_id, order.version)
    assert await counts(maker) == {"order": 1, "payment": 1}


async def test_provider_uncertainty_cannot_be_requoted(shop, monkeypatch):
    service, port, maker, _ = shop
    shown = await quoted(service)

    async def pending(*args, **kwargs):
        raise ProviderUnknown("等待核实")

    monkeypatch.setattr(port, "create_order", pending)
    pending_order = await service.commit_checkout(1, shown.purchase_id, shown.version)
    assert pending_order.stage == "unknown"
    with pytest.raises(ConflictError):
        await service.requote_rejected_order(1, shown.purchase_id, pending_order.version)
    assert await operations(maker, "update_cart") == 1
    assert await operations(maker, "order") == 1
    assert await counts(maker) == {"order": 0, "payment": 0}
