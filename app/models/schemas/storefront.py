"""The demo store owns generated SKUs. Other stores sell explicit offers only."""

from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field

from app.models.schemas.merchant import Label

DEFAULT_STORE = "demo-store"
StoreId = Annotated[
    str, Field(min_length=3, max_length=48, pattern=r"^[a-z0-9][a-z0-9-]+[a-z0-9]$")
]


def dataset_for(root: str, store: str) -> str:
    """Each storefront has a stable namespace within its bound provider."""
    return (
        root if store == DEFAULT_STORE else str(uuid5(NAMESPACE_URL, f"agent-store/{root}/{store}"))
    )


class StoreCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    store_id: StoreId
    display_name: Label
    operator_user_id: int = Field(strict=True, gt=0)


class AccessChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["operator", "viewer", "revoke"]
