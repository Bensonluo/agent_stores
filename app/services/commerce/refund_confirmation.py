"""Durable, order-bound confirmation state for commerce refunds.

A refund request is conversation state, not a provider operation. The purchase
stays ``paid`` until a fresh confirmation consumes this record and the purchase
service reserves the exactly-once refund operation.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal, cast
from uuid import uuid4

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import ValidationError
from app.models.database.session import ChatSession
from app.models.schemas.commerce import CommerceView, PaymentBlock, QuoteBlock
from app.services.chat.coordination import ConversationAccessError
from app.services.dialogue.i18n import CONFIRMATION_EXPIRED, LANG_EN, LANG_ZH

PENDING_REFUND_KEY = "commerce_pending_refund"
_RefundCopy = Literal["cancelled", "not_pending", "stale", "unavailable"]


def _payment(view: CommerceView) -> PaymentBlock | None:
    return next((block for block in view.blocks if isinstance(block, PaymentBlock)), None)


@dataclass(frozen=True)
class PendingRefund:
    """The exact paid order and version the visitor was asked to confirm."""

    action_id: str
    purchase_id: str
    purchase_version: int
    order_id: str
    payment_id: str
    total_minor: int
    staged_at: float
    explicit_target: bool = False
    review_required: bool = False

    @classmethod
    def for_view(
        cls, view: CommerceView, *, now: float, explicit_target: bool = False
    ) -> "PendingRefund":
        payment = _payment(view)
        if (
            view.stage != "paid"
            or payment is None
            or payment.status != "paid"
            or payment.payment_id is None
        ):
            raise ValidationError("只有支付记录完整的已支付订单可以暂存退款")
        return cls(
            action_id=str(uuid4()),
            purchase_id=view.purchase_id,
            purchase_version=view.version,
            order_id=payment.order_id,
            payment_id=payment.payment_id,
            total_minor=payment.total_minor,
            staged_at=now,
            explicit_target=explicit_target,
        )

    @classmethod
    def from_metadata(cls, value: Any) -> "PendingRefund | None":
        if not isinstance(value, dict):
            return None
        strings = [value.get(key) for key in ("action_id", "purchase_id", "order_id", "payment_id")]
        version, total = value.get("purchase_version"), value.get("total_minor")
        staged_at = value.get("staged_at")
        if (
            not all(isinstance(item, str) and item for item in strings)
            or type(version) is not int
            or version < 0
            or type(total) is not int
            or total < 0
            or isinstance(staged_at, bool)
            or not isinstance(staged_at, (int, float))
            or not math.isfinite(staged_at)
        ):
            return None
        return cls(
            action_id=cast(str, strings[0]),
            purchase_id=cast(str, strings[1]),
            purchase_version=version,
            order_id=cast(str, strings[2]),
            payment_id=cast(str, strings[3]),
            total_minor=total,
            staged_at=float(staged_at),
            explicit_target=value.get("explicit_target") is True,
            review_required=value.get("review_required") is True,
        )

    def as_metadata(self) -> dict[str, str | int | float]:
        return {
            "action_id": self.action_id,
            "purchase_id": self.purchase_id,
            "purchase_version": self.purchase_version,
            "order_id": self.order_id,
            "payment_id": self.payment_id,
            "total_minor": self.total_minor,
            "staged_at": self.staged_at,
            "explicit_target": self.explicit_target,
            "review_required": self.review_required,
        }

    def matches(self, view: CommerceView) -> bool:
        payment = _payment(view)
        return (
            view.stage == "paid"
            and payment is not None
            and payment.status == "paid"
            and self.purchase_id == view.purchase_id
            and self.purchase_version == view.version
            and self.order_id == payment.order_id
            and self.payment_id == payment.payment_id
            and self.total_minor == payment.total_minor
        )

    def expired(self, *, now: float, ttl_seconds: int) -> bool:
        return ttl_seconds > 0 and now - self.staged_at > ttl_seconds


class RefundConfirmationStore:
    """Session-scoped persistence; all writes verify the authenticated owner."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def load(self, owner: int, session_id: int) -> PendingRefund | None:
        async with self._sessions() as db:
            metadata = await db.scalar(
                select(ChatSession.session_metadata).where(
                    ChatSession.id == session_id, ChatSession.user_id == owner
                )
            )
        return PendingRefund.from_metadata((metadata or {}).get(PENDING_REFUND_KEY))

    async def stage(self, owner: int, session_id: int, pending: PendingRefund) -> None:
        async with self._sessions() as db:
            row = await db.get(ChatSession, session_id)
            if row is None or row.user_id != owner:
                raise ConversationAccessError("Session unavailable")
            metadata = dict(row.session_metadata or {})
            await db.execute(
                update(ChatSession)
                .where(ChatSession.id == session_id, ChatSession.user_id == owner)
                .values(session_metadata={**metadata, PENDING_REFUND_KEY: pending.as_metadata()})
            )
            await db.commit()

    async def clear(self, owner: int, session_id: int, action_id: str) -> bool:
        """Atomically consume one action; an older action cannot clear a newer one."""

        async with self._sessions() as db:
            row = await db.get(ChatSession, session_id)
            if row is None or row.user_id != owner:
                raise ConversationAccessError("Session unavailable")
            metadata = dict(row.session_metadata or {})
            current = metadata.get(PENDING_REFUND_KEY)
            if not isinstance(current, dict) or current.get("action_id") != action_id:
                return False
            remaining = {key: value for key, value in metadata.items() if key != PENDING_REFUND_KEY}
            result = await db.execute(
                update(ChatSession)
                .where(
                    ChatSession.id == session_id,
                    ChatSession.user_id == owner,
                    func.coalesce(
                        ChatSession.session_metadata[PENDING_REFUND_KEY]["action_id"].as_string(),
                        "",
                    )
                    == action_id,
                )
                .values(session_metadata=remaining)
            )
            await db.commit()
            # The JSON predicate makes consumption conditional at the database,
            # not only in this process's earlier read. A concurrent replacement
            # yields zero rows and must never authorize the pending dispatch.
            return int(getattr(result, "rowcount", 0) or 0) == 1


def confirmation_prompt(
    pending: PendingRefund, *, english: bool, view: CommerceView | None = None
) -> str:
    amount = f"¥{pending.total_minor // 100}.{pending.total_minor % 100:02d}"
    quote = next((b for b in view.blocks if isinstance(b, QuoteBlock)), None) if view else None
    lines = quote.quote.lines if quote and quote.quote.total_minor == pending.total_minor else []
    items = "、".join(f"{line.name} × {line.quantity}" for line in lines[:3])
    if len(lines) > 3:
        items += "…"
    if english:
        item_copy = f"\nItems: {items}" if items else ""
        return (
            f"Please confirm the simulated refund: order {pending.order_id} will be refunded "
            f"in full ({amount}). No real funds move.{item_copy}\n"
            'Reply "confirm refund" to proceed, or "cancel" to abandon.'
        )
    item_copy = f"\n商品：{items}" if items else ""
    return (
        f"请确认模拟退款：订单 {pending.order_id} 将全额退款 {amount}，不会发生真实资金流动。"
        f"{item_copy}\n"
        "回复“确认退款”执行，或回复“取消”放弃。"
    )


def refund_copy(kind: _RefundCopy, *, english: bool) -> str:
    copies: dict[_RefundCopy, tuple[str, str]] = {
        "cancelled": (
            "已取消退款申请，未执行退款。",
            "The refund request has been cancelled. No refund was executed.",
        ),
        "not_pending": (
            "当前没有待确认的退款申请，未执行退款。如需退款，请先回复“我要退款”。",
            "There is no refund awaiting confirmation. No refund was executed. "
            'Reply "I want a refund" first if you still need one.',
        ),
        "stale": (
            "订单状态已变化，此前的退款确认已失效，未执行退款。请重新发起退款申请。",
            "The order state has changed. The earlier refund confirmation is no longer "
            "valid and nothing was executed. Please request the refund again.",
        ),
        "unavailable": (
            "只有当前已支付且支付记录完整的订单可以申请退款，未执行退款。",
            "Only a current paid order with complete payment details can request a refund. "
            "No refund was executed.",
        ),
    }
    chinese, english_copy = copies[kind]
    return english_copy if english else chinese


def expired_copy(*, english: bool) -> str:
    return CONFIRMATION_EXPIRED[LANG_EN if english else LANG_ZH]
