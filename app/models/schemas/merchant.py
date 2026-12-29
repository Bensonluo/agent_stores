from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: str = Field(default="", max_length=100)
    category: str = Field(default="", max_length=64)
    state: Literal["", "empty", "low"] = ""
    origin: Literal["", "generated", "merchant"] = ""
    limit: int = Field(default=25, ge=1, le=50)
    cursor: str = Field(default="", max_length=100)


class History(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(default="", max_length=64)
    order_id: str = Field(default="", max_length=64)
    status: Literal[
        "", "awaiting_payment", "processing", "paid", "failed", "expired", "refunded"
    ] = ""
    after_sale: Literal["", "requested", "returning", "refunded", "rejected"] = ""
    fulfillment: Literal["", "pending", "accepted", "shipped", "completed", "overdue"] = ""
    kind: Literal["", "reserve", "release", "adjust"] = ""
    until: date | None = Field(default=None, ge=date(1970, 1, 1), le=date(9999, 12, 30))
    days: int = Field(default=7, ge=1, le=31)
    cursor: int = Field(default=0, ge=0, le=1000000)
    limit: int = Field(default=25, ge=1, le=50)


Label = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[^<>\x00-\x1F]+$")]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    name: Label
    category: Label
    attributes: dict[Label, Label] = Field(min_length=1, max_length=24)
    price: int = Field(ge=1, le=99999999)
    initial: int = Field(ge=0, le=99999)
    cap: int = Field(ge=1, le=99)


class Publish(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    listed: bool
    revision: int = Field(ge=1, le=2147483647)


class Adjustment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    delta: int = Field(ge=-999, le=999)
    reason: Literal["restock", "gain", "loss", "damage", "correction"]
    expected_version: int = Field(ge=0, le=2147483647)
    reverses_id: str | None = Field(default=None, max_length=64)


class ProductEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    revision: int = Field(ge=1, le=2147483647)
    price: int = Field(ge=1, le=99999999)
    cap: int = Field(ge=1, le=99)
    name: Label


class OrderAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    action: Literal[
        "accept", "ship", "complete", "approve", "reject", "receive", "write_off", "cancel"
    ]
    # Preserve the original command digest for existing replay keys.
    cancel_reason: Literal["cannot_deliver", "out_of_stock", "other"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    unavailable_sku: Label | None = Field(default=None, exclude_if=lambda v: v is None)
    revision: int = Field(ge=0)
    rejection: Label | None = None
    carrier: Label | None = None
    tracking: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{3,64}$")


Command = Draft | Publish | Adjustment | ProductEdit | OrderAction
