"""Typed external commerce boundary: facts come only from the provider.

The protocol accepts structured search/pagination and multi-line cart
mutations. It never parses user language: the LLM Agent constructs typed
arguments, while owner binding and idempotency remain local, non-semantic
orchestration concerns.
"""

from collections.abc import Awaitable
from typing import Any, Literal, Protocol, TypedDict

from app.models.schemas.commerce import (
    CartLineSelection,
    CartSnapshot,
    CatalogFilters,
    CatalogItem,
    CatalogPage,
    CatalogTaxonomy,
    MintCategoryOutcome,
    OrderSnapshot,
    PaymentSnapshot,
    QuoteSnapshot,
    RefundSnapshot,
)

CommerceSort = Literal["relevance", "price_asc", "price_desc", "newest"]


class ProviderOperationReceipt(TypedDict):
    """Normalized provider operation receipt used for unknown reconciliation.

    ``status`` is the provider's own verdict on a request key:

    - ``completed`` / ``failed``: it ran, and did / did not succeed.
    - ``not_found``: it DEFINITELY never committed under that key — a
      guarantee only a provider whose work and receipt commit together can
      give, and the one verdict that lets the caller release the operation.
    - ``unknown``: not known (still working, or a lagging copy). The caller
      keeps the operation pending.

    A lookup that raises (transport failure) is "not known" too, and so is a
    port that answers ``None``: neither is a verdict.
    """

    kind: str
    status: Literal["completed", "failed", "unknown", "not_found"]
    data: dict[str, Any]


class ProviderRejected(Exception):
    """Definitive refusal; no successful external operation is implied."""


class ProviderUnknown(Exception):
    """A call may have committed. Reconcile its original request key."""


class CommercePort(Protocol):
    mode: str

    def search_products(
        self,
        owner_user_id: int,
        query: str,
        *,
        filters: CatalogFilters | None = None,
        sort: CommerceSort = "relevance",
        page_size: int = 10,
        page_token: str | None = None,
    ) -> Awaitable[CatalogPage]: ...

    def catalog_categories(
        self,
        owner_user_id: int,
        *,
        category_ids: set[str] | None = None,
    ) -> Awaitable[CatalogTaxonomy]: ...

    def propose_category(
        self,
        owner_user_id: int,
        *,
        request_key: str,
        name: str,
        description: str,
        domain: str,
        attributes: list[tuple[str, list[str]]],
        variant_key: str,
        variant_values: list[str],
        base_price_minor: int,
        source_query: str = "",
        brand_styles: list[dict[str, str]] | None = None,
    ) -> Awaitable[MintCategoryOutcome]: ...

    def get_product(self, owner_user_id: int, sku_id: str) -> Awaitable[CatalogItem]: ...

    def update_cart_lines(
        self,
        owner_user_id: int,
        cart_id: str | None,
        expected_cart_version: int | None,
        lines: list[CartLineSelection],
        request_key: str,
    ) -> Awaitable[CartSnapshot]: ...

    def get_cart(self, owner_user_id: int, cart_id: str) -> Awaitable[CartSnapshot]: ...

    def prepare_checkout(
        self,
        owner_user_id: int,
        cart_id: str,
        expected_cart_version: int,
        request_key: str,
    ) -> Awaitable[QuoteSnapshot]: ...

    def create_order(
        self, owner_user_id: int, quote_id: str, request_key: str
    ) -> Awaitable[OrderSnapshot]: ...

    def create_payment(
        self, owner_user_id: int, order_id: str, request_key: str
    ) -> Awaitable[PaymentSnapshot]: ...

    def mock_pay(
        self, owner_user_id: int, payment_id: str, request_key: str
    ) -> Awaitable[PaymentSnapshot]: ...

    def refund_order(
        self, owner_user_id: int, order_id: str, request_key: str
    ) -> Awaitable[RefundSnapshot]: ...

    def get_order(self, owner_user_id: int, order_id: str) -> Awaitable[OrderSnapshot]: ...

    def get_status(self, owner_user_id: int, payment_id: str) -> Awaitable[PaymentSnapshot]: ...

    def lookup_operation(
        self, owner_user_id: int, request_key: str
    ) -> Awaitable[ProviderOperationReceipt | None]: ...


__all__ = [
    "CommercePort",
    "CommerceSort",
    "ProviderOperationReceipt",
    "ProviderRejected",
    "ProviderUnknown",
]
