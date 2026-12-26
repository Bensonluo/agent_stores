"""Bind text replies to the last question actually saved in this conversation.

A purchase can outlive a chat, become inactive, or have its quote replaced.
Its current stage alone cannot identify the action a visitor just reviewed.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database.message import Message
from app.models.enums.message import MessageRole, MessageStatus
from app.models.schemas.commerce import ApprovalCard
from app.services.commerce.refund_confirmation import PendingRefund


def approval_reference(card: ApprovalCard) -> dict[str, Any]:
    """Use the same identity as a structured GuestApprovalAction."""
    return card.model_dump(
        include={
            "action",
            "purchase_id",
            "purchase_version",
            "generation",
            "quote_hash",
            "total_minor",
            "currency",
        }
    )


@dataclass(frozen=True)
class ConfirmationContext:
    approval: dict[str, Any] | None = None
    refund_id: str | None = None
    refund_scope: PendingRefund | None = None

    def metadata(self, epoch: int) -> dict[str, Any]:
        prompt: dict[str, Any]
        if self.refund_scope:
            # A scope question is deliberately not a pending refund. It can
            # only lead to the separate, itemised confirmation question.
            prompt = {"scope": self.refund_scope.as_metadata()}
        elif self.refund_id:
            prompt = {"refund_id": self.refund_id}
        elif self.approval:
            prompt = {"approval": self.approval}
        else:
            return {}
        return {"commerce_prompt": {"epoch": epoch, **prompt}}

    @classmethod
    async def previous(
        cls, sessions: Callable[[], AsyncSession], session_id: int, expected_epoch: int
    ) -> "ConfirmationContext":
        """A routing hint only until rechecked under the session lock."""
        async with sessions() as db:
            last = await db.scalar(
                select(Message)
                .where(Message.session_id == session_id)
                .order_by(Message.id.desc())
                .limit(1)
            )
        # Never search past an intervening answer or a failed/cleared turn.
        if (
            last is None
            or last.role != MessageRole.ASSISTANT
            or last.status != MessageStatus.COMPLETED
        ):
            return cls()
        prompt = (last.message_metadata or {}).get("commerce_prompt")
        if not isinstance(prompt, dict) or prompt.get("epoch") != expected_epoch:
            return cls()
        approval = prompt.get("approval")
        refund_id = prompt.get("refund_id")
        return cls(
            approval=approval if isinstance(approval, dict) else None,
            refund_id=refund_id if isinstance(refund_id, str) else None,
            refund_scope=PendingRefund.from_metadata(prompt.get("scope")),
        )
