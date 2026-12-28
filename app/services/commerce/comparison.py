"""Build a bounded comparison from the current provider-backed candidates."""

from collections.abc import Callable
from typing import Any

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import CatalogItem, ProductComparison
from app.services.dialogue.tools import ToolDefinition, ToolRegistry


def is_catalog_field(name: str) -> bool:
    """Fields displayed separately from product attributes are already known."""
    return name.strip().casefold() in {
        "价格",
        "售价",
        "单价",
        "price",
        "unit price",
        "unit_price",
        "unit_price_minor",
        "库存",
        "stock",
        "inventory",
        "availability",
        "available_quantity",
        "限购",
        "限购数量",
        "purchase limit",
        "limit",
        "max_order_quantity",
    }


def _project(selected: list[CatalogItem], attribute_keys: list[str]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for item in selected:
        attributes = [
            {"name": key, "value": item.attributes[key]}
            for key in attribute_keys
            if key in item.attributes
        ]
        items.append(
            {
                "sku_id": item.sku_id,
                "name": item.name,
                "unit_price_minor": item.unit_price_minor,
                "currency": item.currency,
                "available_quantity": item.available_quantity,
                **({"store_id": item.attributes["商户"]} if "商户" in item.attributes else {}),
                "attributes": attributes,
                "unknown": [
                    key
                    for key in attribute_keys
                    if key not in item.attributes and not is_catalog_field(key)
                ],
            }
        )
    return {"items": items}


_IDENTITY_FIELDS = {"品牌", "系列", "型号", "brand", "series", "model"}


def differing_specs(comparison: ProductComparison) -> list[str]:
    """Compare only attributes known for every selected SKU, in comparison order."""
    rows = [{field.name: field.value for field in item.attributes} for item in comparison.items]
    return [
        key
        for key in rows[0]
        if key.strip().casefold() not in _IDENTITY_FIELDS
        and all(row.get(key, "").strip() for row in rows)
        and len({row[key].strip() for row in rows}) > 1
    ]


def compare_selection(
    selected: list[CatalogItem], previous: ProductComparison | None
) -> ProductComparison:
    """Button selections already identify exact SKUs. Choose axes without a second planner."""
    ids = {item.sku_id for item in selected}
    if len(ids) != len(selected) or not 2 <= len(ids) <= 3:
        raise ValidationError("Choose two or three distinct displayed SKUs")
    keys = list(dict.fromkeys(k for item in selected for k in item.attributes))
    keys.sort(key=lambda key: key.strip().casefold() in _IDENTITY_FIELDS)
    axes = [check.attribute for item in selected for check in item.requirement_conflicts]
    axes.extend(
        check.attribute
        for item in selected
        for check in item.need_checks
        if check.attribute in keys
    )
    if previous and ids == {row.sku_id for row in previous.items}:
        for row in previous.items:
            axes.extend(field.name for field in row.attributes)
            axes.extend(row.unknown)
    axes.extend(k for k in keys if len({item.attributes.get(k) for item in selected}) > 1)
    axes.extend(keys)
    return ProductComparison.model_validate(_project(selected, list(dict.fromkeys(axes))[:6]))


def register_comparison_tool(
    registry: ToolRegistry,
    get_candidates: Callable[[], list[CatalogItem]],
    on_comparison: Callable[[dict[str, Any]], None],
    required_skus: set[str] | None = None,
) -> None:
    """Register one comparison projection, with model-selected axes but provider values.

    Callers own the current candidate scope and delivery lifecycle. They should
    clear any previous comparison after the candidate set changes.
    """

    async def compare(args: dict[str, Any]) -> dict[str, Any]:
        sku_ids = args.get("sku_ids")
        attribute_keys = args.get("attribute_keys")
        if (
            not isinstance(sku_ids, list)
            or not 2 <= len(sku_ids) <= 3
            or any(not isinstance(sku, str) or not sku.strip() or len(sku) > 64 for sku in sku_ids)
            or len(set(sku_ids)) != len(sku_ids)
        ):
            raise ValidationError("Choose two or three distinct displayed SKUs")
        if required_skus is not None and set(sku_ids) != required_skus:
            raise ValidationError("Compare exactly the products selected by the visitor")
        if (
            not isinstance(attribute_keys, list)
            or not 1 <= len(attribute_keys) <= 6
            or any(
                not isinstance(key, str) or not key.strip() or len(key) > 64
                for key in attribute_keys
            )
            or len(set(attribute_keys)) != len(attribute_keys)
        ):
            raise ValidationError("Choose one to six distinct attribute names")

        candidates = {item.sku_id: item for item in get_candidates()}
        if any(sku not in candidates for sku in sku_ids):
            raise ValidationError("Comparison is limited to the currently displayed candidates")

        comparison = _project([candidates[sku] for sku in sku_ids], attribute_keys)
        on_comparison(comparison)
        # Match the other commerce tools' data boundary: product names and
        # attribute values remain untrusted provider data in the model context.
        from app.services.commerce.tools import CATALOG_DATA_TAGS, PROVIDER_DATA_NOTICE, delimited

        return {
            "source": "provider-data",
            "notice": PROVIDER_DATA_NOTICE,
            "comparison": delimited(CATALOG_DATA_TAGS, comparison),
        }

    registry.register(
        ToolDefinition(
            name="commerce_compare_products",
            intent="commerce:compare_products",
            description=(
                "Compare two or three currently displayed product SKUs using relevant "
                "provider attribute names. Select the axes from the user's needs and "
                "the displayed data; a missing attribute is marked not provided. "
                "Never invent values or infer product quality from missing information. "
                "This creates a read-only comparison and does not add to the cart."
            ),
            required_slots=["sku_ids", "attribute_keys"],
            handler=compare,
            parameters_schema={
                "type": "object",
                "properties": {
                    "sku_ids": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 3,
                        "items": {"type": "string", "minLength": 1, "maxLength": 64},
                    },
                    "attribute_keys": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 6,
                        "items": {"type": "string", "minLength": 1, "maxLength": 64},
                    },
                },
                "required": ["sku_ids", "attribute_keys"],
                "additionalProperties": False,
            },
        )
    )
