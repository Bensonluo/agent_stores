"""Resolve a refund target from owner-scoped purchase records.

The caller's agent interprets which purchase the visitor means. This module
checks only identifiers and domain facts; it never interprets language or
executes a refund.
"""

from dataclasses import dataclass
from typing import Literal

from sqlalchemy import or_, select

from app.models.database.commerce import PurchaseSession
from app.models.schemas.commerce import CommerceView, PaymentBlock, QuoteSnapshot
from app.services.commerce.service import PurchaseService


@dataclass(frozen=True)
class RefundTarget:
    status: Literal["selected", "ambiguous", "unavailable"]
    view: CommerceView | None = None


async def refundable_order_choices(service: PurchaseService, owner: int, *, english: bool) -> str:
    """Show a bounded, owner-scoped list so a visitor can identify an order."""
    async with service.sessions() as db:
        rows = (
            await db.scalars(
                select(PurchaseSession)
                .where(PurchaseSession.owner_user_id == owner, PurchaseSession.stage == "paid")
                .order_by(PurchaseSession.created_at.desc(), PurchaseSession.id.desc())
                .limit(5)
            )
        ).all()
        details: list[str] = []
        for row in rows:
            if not row.order_id or not row.quote_snapshot:
                continue
            try:
                quote = QuoteSnapshot.model_validate(row.quote_snapshot)
            except ValueError:
                continue
            names = "、".join(f"{line.name} × {line.quantity}" for line in quote.lines[:2])
            if len(quote.lines) > 2:
                names += "…"
            amount = f"¥{quote.total_minor // 100}.{quote.total_minor % 100:02d}"
            details.append(f"{len(details) + 1}. {row.order_id} · {names} · {amount}")
    intro = (
        "You have multiple paid orders. Which would you like refunded? "
        "Here are up to five recent orders:"
        if english
        else "您有多个已支付订单，请告诉我要退款的订单。以下是最近最多五笔："
    )
    return f"{intro}\n" + "\n".join(details) if details else intro


async def resolve_refund_target(
    service: PurchaseService, owner: int, purchase_id: str | None = None
) -> RefundTarget:
    """Select an explicitly identified purchase or the sole paid purchase.

    An ambiguous request is never resolved by picking the newest purchase.
    All database lookups are owner-scoped, and the selected purchase is read
    through the service again to refresh authoritative state before staging.
    """
    if type(owner) is not int or owner <= 0:
        return RefundTarget("unavailable")
    if purchase_id is not None and (not isinstance(purchase_id, str) or not purchase_id):
        return RefundTarget("unavailable")
    async with service.sessions() as db:
        statement = select(PurchaseSession.id).where(
            PurchaseSession.owner_user_id == owner,
            PurchaseSession.stage == "paid",
        )
        if purchase_id is not None:
            statement = statement.where(
                or_(
                    PurchaseSession.id == purchase_id,
                    PurchaseSession.order_id == purchase_id,
                )
            )
        identifiers = list((await db.scalars(statement.limit(2))).all())
    if not identifiers:
        return RefundTarget("unavailable")
    if len(identifiers) > 1:
        return RefundTarget("ambiguous")
    view = await service.status(owner, identifiers[0])
    payment = next((block for block in view.blocks if isinstance(block, PaymentBlock)), None)
    if (
        view.stage != "paid"
        or payment is None
        or payment.status != "paid"
        or not payment.payment_id
    ):
        return RefundTarget("unavailable")
    return RefundTarget("selected", view)
