"""Admin-facing schemas for commerce taxonomy and coverage workflows."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.schemas.commerce import CatalogCategory, CatalogTaxonomy, CategoryAttribute


class BrandStyle(BaseModel):
    """One LLM-authored (brand, series) pairing for a minted category.

    Minted categories carry their own naming matrix instead of borrowing
    the static ``BRANDS`` × ``SERIES_WORDS`` grid, so a runtime-minted
    "食用油" reads like a real shelf (金穗坊 小榨原香) rather than the
    static-catalog default (恒锐 Astro).
    """

    model_config = ConfigDict(extra="forbid")

    brand: str = Field(min_length=1, max_length=16)
    series: str = Field(min_length=1, max_length=16)


class RegistryCategory(CatalogCategory):
    """Internal category lifecycle metadata not exposed on provider wires."""

    model_config = ConfigDict(extra="forbid")

    attributes: list[CategoryAttribute] = Field(default_factory=list, max_length=16)
    parent_id: str | None = Field(default=None, max_length=64)
    domain: str = Field(default="general", min_length=1, max_length=64)
    provider_policy: Literal["generated", "external", "unsupported"] = "generated"
    status: Literal["active", "planned", "deprecated"] = "active"
    provider_aliases: list[str] = Field(default_factory=list, max_length=32)
    base_price_minor: int | None = Field(default=None, ge=0)
    # LLM-authored naming matrix for minted categories. Absent (legacy
    # rows, static categories) falls back to the static naming grid.
    brand_styles: list[BrandStyle] | None = Field(default=None, max_length=8)
    # Variant axis: the fourth SKU address dimension (颜色/尺码/规格/...).
    # Registry-internal only; the public provider wire stays 4-field.
    variant_key: str = Field(default="颜色", min_length=1, max_length=32)
    variant_values: list[str] = Field(
        default_factory=lambda: ["黑色", "白色", "银色", "灰色"], min_length=1, max_length=8
    )

    def catalog_entry(self) -> CatalogCategory:
        """Expose a filterable variant just like any other verified attribute.

        Only the generated provider owns this variant vocabulary. An external
        adapter must never inherit the registry's default variant values.
        """
        attributes = list(self.attributes)
        if self.provider_policy == "generated" and self.variant_key not in {
            axis.name for axis in attributes
        }:
            attributes.append(
                CategoryAttribute(name=self.variant_key, allowed_values=self.variant_values)
            )
        return CatalogCategory(
            category_id=self.category_id,
            name=self.name,
            description=self.description,
            attributes=attributes,
        )


class RegistryTaxonomy(BaseModel):
    """Versioned registry taxonomy consumed by generated providers and graph."""

    model_config = ConfigDict(extra="forbid")

    taxonomy_version: str | None = Field(default=None, min_length=1, max_length=64)
    categories: list[RegistryCategory] = Field(min_length=1)

    def to_catalog_taxonomy(self) -> CatalogTaxonomy:
        """Project the public provider wire model without registry metadata."""

        return CatalogTaxonomy(
            categories=[category.catalog_entry() for category in self.categories]
        )


class TaxonomyVersionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(min_length=1, max_length=64)
    taxonomy: RegistryTaxonomy
    activate: bool = False


class TaxonomyVersionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str
    status: Literal["draft", "active", "archived"]
    category_count: int
    attribute_count: int
    activated_at: datetime | None = None


class ExternalCategoryMappingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    internal_category_key: str = Field(min_length=1, max_length=64)
    provider: str = Field(min_length=1, max_length=64)
    external_category_id: str = Field(min_length=1, max_length=128)
    external_path: str = Field(default="", max_length=500)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: Literal["active", "planned", "deprecated"] = "active"


class CoverageEventResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    query: str
    normalized_query: str
    owner_hash: str
    matched_category_ids: list[str]
    nearest_category_ids: list[str]
    result_count: int
    status: Literal["zero_result", "low_result", "wrong_result"]
    created_at: datetime


class CoverageReviewCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: int | None = None
    proposed_type: Literal["category", "alias", "use_case", "relation"]
    proposal_payload: dict[str, Any] = Field(default_factory=dict)


class CoverageReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=1, max_length=128)
    review_note: str = Field(default="", max_length=2000)


class CoverageReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    event_id: int | None
    proposed_type: Literal["category", "alias", "use_case", "relation"]
    proposal_payload: dict[str, Any]
    status: Literal["pending", "approved", "rejected"]
    reviewer: str | None
    review_note: str


class CoverageMetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_events: int
    zero_result_events: int
    low_result_events: int
    pending_reviews: int
    approved_reviews: int
    rejected_reviews: int
