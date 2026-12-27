"""Prepare owner-scoped order assistance without executing a refund.

The chat boundary owns locking and persistence. A prepared refund must only be
staged after its confirmation prompt has been persisted successfully.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.exceptions import ConflictError, ValidationError
from app.models.schemas.commerce import CommerceView, StatusBlock
from app.models.schemas.session_key import SessionKey
from app.services.chat.citations import normalize_citations
from app.services.commerce.refund_confirmation import PendingRefund, confirmation_prompt
from app.services.commerce.refund_selection import resolve_refund_target
from app.services.commerce.service import PurchaseService


class OrderAssistanceAction(BaseModel):
    """A click on one displayed order, never an instruction to issue a refund."""

    model_config = ConfigDict(extra="forbid")
    action: Literal[
        "view_return_policy",
        "request_full_refund",
        "refresh_quote",
        "defer_checkout",
        "defer_payment",
    ]
    purchase_id: SessionKey
    purchase_version: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def check_version(self) -> "OrderAssistanceAction":
        versioned = self.action in {"refresh_quote", "defer_checkout", "defer_payment"}
        if versioned != (self.purchase_version is not None):
            raise ValueError("A purchase version is required only for quote or deferral actions")
        return self


@dataclass(frozen=True)
class PreparedOrderAssistance:
    view: CommerceView
    content: str
    pending: PendingRefund | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    performed: bool = False


def blocked_approval_view(
    view: CommerceView, reason: Literal["policy_unverified", "inactive_purchase"]
) -> CommerceView:
    message = (
        "尚未确认购物车商品符合必要条件，请先核实或调整需求。"
        if reason == "policy_unverified"
        else "这笔购买已不是当前可操作的购买，仅可查看其状态。"
    )
    blocks = [
        block.model_copy(update={"message": message, "blocked_approval_reason": reason})
        if isinstance(block, StatusBlock)
        else block
        for block in view.blocks
    ]
    return view.model_copy(update={"approval": None, "blocks": blocks})


async def defer_quote(
    service: PurchaseService, owner: int, purchase_id: str, version: int, *, english: bool
) -> PreparedOrderAssistance:
    """Use the original version in the atomic withdrawal, even after a tab switch."""
    try:
        view = await service.defer_checkout(owner, purchase_id, version)
    except (ConflictError, ValidationError):
        view = await service.status(owner, purchase_id)
        if view.stage in {"cart", "quoted"} and not await service.is_active_purchase(
            owner, purchase_id
        ):
            view = blocked_approval_view(view, "inactive_purchase")
        return PreparedOrderAssistance(
            view,
            "This purchase has changed. No quote was withdrawn. Check the current status."
            if english
            else "购买状态已变化，本次未撤销报价，请先核对当前状态。",
        )
    return PreparedOrderAssistance(
        view,
        "Your cart is saved. You can check out again when ready."
        if english
        else "已暂不下单，购物车仍保留。准备好后可重新结算。",
        performed=True,
    )


async def prepare_order_assistance(
    service: PurchaseService,
    owner: int,
    action: OrderAssistanceAction,
    *,
    english: bool,
    now: float,
    policy_answer: Callable[[str], Awaitable[tuple[str, list[dict[str, Any]]]]] | None = None,
) -> PreparedOrderAssistance | None:
    """Read this exact purchase and prepare an informational or staging result.

    Missing, foreign and ineligible orders never fall back to another order.
    This function does not stage or execute refunds, and does not mutate a cart.
    Quote actions can refresh or withdraw a quote. No action creates or pays an order.
    """
    if action.action == "defer_checkout":
        assert action.purchase_version is not None
        return await defer_quote(
            service, owner, action.purchase_id, action.purchase_version, english=english
        )
    if action.action == "defer_payment":
        # An unpaid order can be independent of the visitor's current cart.
        # Closing its card is a status read, never a request to cancel the order.
        view = await service.status(owner, action.purchase_id)
        if view.stage != "awaiting_payment" or view.version != action.purchase_version:
            return PreparedOrderAssistance(
                view,
                "This order has changed. Check its current status."
                if english
                else "订单状态已变化，请先核对当前状态。",
            )
        return PreparedOrderAssistance(
            view.model_copy(update={"approval": None}),
            "This order is still unpaid. View the order again to resume payment."
            if english
            else "这笔订单尚未付款。需要继续支付时，请点击「查看这笔订单」。",
        )
    if action.action == "refresh_quote":
        view = await service.status(owner, action.purchase_id)
        if view.stage not in {"cart", "quoted"} or view.version != action.purchase_version:
            content = (
                "This purchase has changed. Check its current status before continuing."
                if english
                else "这笔购买状态已变化，请重新核对后再操作。"
            )
            if view.stage in {
                "cart",
                "quoted",
                "awaiting_payment",
            } and not await service.is_active_purchase(owner, action.purchase_id):
                view = blocked_approval_view(view, "inactive_purchase")
            return PreparedOrderAssistance(view, content)
        assert action.purchase_version is not None
        view = await service.prepare_checkout(owner, action.purchase_id, action.purchase_version)
        if view.stage == "quoted" and not await service.is_active_purchase(
            owner, action.purchase_id
        ):
            return PreparedOrderAssistance(
                blocked_approval_view(view, "inactive_purchase"),
                "The quote was refreshed for reference. This purchase is no longer active, and cannot be confirmed."
                if english
                else "已重新核算报价供参考。这笔购买已不是当前可操作的购买，不能确认下单。",
                performed=True,
            )
        content = (
            (
                "Please review the new quote. No order has been placed."
                if english
                else "请核对新报价，尚未下单。"
            )
            if view.stage == "quoted"
            else (
                "The quote could not be confirmed. Check this purchase's current status."
                if english
                else "报价暂未确认，请核对这笔购买的当前状态。"
            )
        )
        return PreparedOrderAssistance(
            view, content, performed=view.stage == "quoted" and view.approval is not None
        )
    if action.action == "request_full_refund":
        selected = await resolve_refund_target(service, owner, action.purchase_id)
        if selected.view is None:
            return None
        pending = PendingRefund.for_view(selected.view, now=now, explicit_target=True)
        return PreparedOrderAssistance(
            selected.view,
            confirmation_prompt(pending, english=english, view=selected.view),
            pending,
        )

    view = await service.status(owner, action.purchase_id)
    citations: list[dict[str, Any]]
    if policy_answer is None:
        answer, citations = "", []
    else:
        try:
            answer, citations = await policy_answer(
                "What is the return policy?" if english else "退货政策是什么"
            )
        except Exception:
            answer, citations = "", []
    if not answer.strip():
        return PreparedOrderAssistance(
            view,
            "The return policy is unavailable. Please try again."
            if english
            else "退货政策暂时无法查询，请稍后再试。",
        )
    disclaimer = (
        "This is general policy. Item-specific eligibility has not been confirmed."
        if english
        else "以上是通用政策，尚未确认本单商品是否符合退货条件。"
    )
    return PreparedOrderAssistance(
        view, f"{answer}\n\n{disclaimer}", citations=normalize_citations(citations)
    )
