"""Explicit order assistance keeps reads and staged intent bound to one order."""

import pytest
from pydantic import ValidationError

from app.core.exceptions import NotFoundError
from app.services.commerce.order_actions import OrderAssistanceAction, prepare_order_assistance
from app.tests.unit.services.commerce.test_refund_confirmation import (
    OWNER,
    _paid,
    _pending,
    _refund_operations,
)
from app.tests.unit.services.commerce.test_staged_confirmation import shop as shop


async def test_full_refund_click_only_prepares_selected_paid_order(shop):
    service, maker = shop
    first, second = await _paid(service), await _paid(service)
    action = OrderAssistanceAction(action="request_full_refund", purchase_id=first.purchase_id)
    prepared = await prepare_order_assistance(service, OWNER, action, english=False, now=100)
    assert prepared is not None and prepared.pending is not None
    assert prepared.pending.purchase_id == first.purchase_id
    assert "全额退款" in prepared.content
    assert await _pending(maker) is None
    assert not await _refund_operations(maker)
    assert (await service.status(OWNER, second.purchase_id)).stage == "paid"
    assert (
        await prepare_order_assistance(service, OWNER + 1, action, english=False, now=100) is None
    )


async def test_policy_click_is_read_only_and_handles_missing_evidence(shop):
    service, maker = shop
    first, second = await _paid(service), await _paid(service)
    action = OrderAssistanceAction(action="view_return_policy", purchase_id=first.purchase_id)

    async def answer(question):
        assert question == "退货政策是什么"
        return "一般商品保持完好。", []

    result = await prepare_order_assistance(
        service, OWNER, action, english=False, now=100, policy_answer=answer
    )
    assert result is not None and result.view.purchase_id == first.purchase_id
    assert "尚未确认" in result.content and result.pending is None
    assert not await _refund_operations(maker)
    assert (await service.status(OWNER, second.purchase_id)).stage == "paid"
    with pytest.raises(NotFoundError):
        await prepare_order_assistance(
            service, OWNER + 1, action, english=False, now=100, policy_answer=answer
        )


@pytest.mark.parametrize("action", ["defer_checkout", "defer_payment", "refresh_quote"])
def test_versioned_actions_require_the_displayed_purchase_version(action):
    with pytest.raises(ValidationError):
        OrderAssistanceAction.model_validate(
            {"action": action, "purchase_id": "11111111-1111-4111-8111-111111111111"}
        )


def test_order_assistance_does_not_accept_ambiguous_or_extra_actions():
    with pytest.raises(ValidationError):
        OrderAssistanceAction.model_validate(
            {"action": "refund", "purchase_id": "11111111-1111-4111-8111-111111111111"}
        )
    with pytest.raises(ValidationError):
        OrderAssistanceAction.model_validate(
            {
                "action": "request_full_refund",
                "purchase_id": "11111111-1111-4111-8111-111111111111",
                "amount": 1,
            }
        )
