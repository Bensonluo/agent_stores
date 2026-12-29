"""Build preview bundles from displayed provider facts, never model-authored prices."""

import re
from decimal import Decimal
from typing import Any, Literal

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import (
    BundleLine,
    BundleOption,
    CartPreview,
    CartPreviewLine,
    CartSnapshot,
    CatalogBlock,
    CatalogItem,
    CommerceView,
)
from app.services.commerce.cart_changes import CartEdit, calculate_cart_changes
from app.services.commerce.catalog_advice import (
    align_catalog_rows,
    bound_recommendations,
    catalog_row_index,
    recommendation_payload,
)

_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MONEY = re.compile(rf"(?:[¥￥]|CNY|RMB)\s*({_NUMBER})|({_NUMBER})\s*(?:元|CNY|RMB|yuan)", re.I)


def _amount(minor: int) -> str:
    return f"¥{minor // 100}" + (f".{minor % 100:02d}" if minor % 100 else "")


def _seller_label(line: BundleLine) -> str:
    """Match the buyer UI. Opaque store keys are for grouping, not display."""
    store = line.attributes.get("商户", "")
    if not store:
        return "demo-store" if re.fullmatch(r"SKU-[0-9]{8}", line.sku_id) else ""
    label = line.attributes.get("店铺", "").strip()
    if not re.fullmatch(r"[^<>\x00-\x1f]{1,80}", label) or label == store:
        label = ""
    if re.fullmatch(r"[a-z][a-z0-9-]{1,22}[a-z0-9]", store) and not re.search(
        r"[0-9a-f]{16,}", store
    ):
        return f"{label} · {store}" if label else store
    return label


def _variant_names(
    options: list[BundleOption], *, seller_shown_separately: bool = False
) -> dict[str, str]:
    """Disambiguate same-name variants without adding noise to other options."""
    groups: dict[str, dict[str, BundleLine]] = {}
    for option in options:
        for line in option.lines:
            groups.setdefault(line.name, {})[line.sku_id] = line
    names: dict[str, str] = {}
    for name, variants in groups.items():
        if len(variants) < 2:
            continue
        # Use at most two shared, differing facts. Missing data never becomes
        # a made-up distinction; keep the SKU if the short labels still tie.
        keys = [
            key
            for key in list(next(iter(variants.values())).attributes)[:17]
            if key not in ("商户", "店铺")
            and len(key) <= 24
            and all(0 < len(row.attributes.get(key, "").strip()) <= 32 for row in variants.values())
            and len({row.attributes[key].strip() for row in variants.values()}) > 1
        ][:2]
        details = {
            sku: " / ".join(f"{key} {line.attributes[key].strip()}" for key in keys)
            for sku, line in variants.items()
        }
        sellers = {sku: _seller_label(line) for sku, line in variants.items()}
        for sku, detail in details.items():
            seller = sellers[sku]
            if detail and list(details.values()).count(detail) == 1:
                names[sku] = f"{name} ({detail})"
            elif seller and list(sellers.values()).count(seller) == 1:
                # Each summary line already appends the seller and subtotal.
                names[sku] = name if seller_shown_separately else f"{name} ({seller})"
            else:
                names[sku] = f"{name} [{sku}]"
    return names


def _bundle_summary(
    option: BundleOption, index: int, english: bool, names: dict[str, str], show_sellers: bool
) -> str:
    rows = []
    for line in option.lines:
        item = f"{names.get(line.sku_id, line.name)} × {line.quantity}"
        seller = _seller_label(line) if show_sellers else ""
        if seller:
            detail = (
                f"{seller} · {_amount(line.subtotal_minor)}" if len(option.lines) > 1 else seller
            )
            item = f"{item} ({detail})"
        rows.append(item)
    items = " + ".join(rows)
    prefix = f"Option {index}" if english else f"方案 {index}"
    parts = [f"{prefix} · {items} = {_amount(option.total_minor)}"]
    preview = option.cart_preview
    if preview and preview.before_minor:
        parts.append(
            ("Cart after adding " if english else "加入后购物车共 ") + _amount(preview.after_minor)
        )
    if option.budget_minor is not None:
        scope = preview.scope if preview else "unknown"
        try:
            require_bundle_budget(option, preview.after_minor if preview else option.total_minor)
        except BudgetError as exc:
            parts.append(exc.english if english else exc.message)
        else:
            subject = preview.after_minor if preview and scope == "cart" else option.total_minor
            if scope != "unknown" or not preview or not preview.before_minor:
                parts.append(
                    ("Remaining " if english else "预算剩余 ")
                    + _amount(option.budget_minor - subject)
                )
    if option.missing:
        parts.append(("Missing " if english else "缺少 ") + ", ".join(option.missing))
    if (preview and not preview.orderable) or any(not line.orderable for line in option.lines):
        parts.append("Check available quantities" if english else "请调整数量，当前无法加购")
    return " · ".join(parts)


def checked_advice(
    advice: str,
    view: CommerceView | None,
    *,
    english: bool,
    built_bundles: bool = False,
    budget_minor: int | None = None,
    bind_catalog: bool = False,
) -> str:
    """Keep comparisons per unit. Only a fresh, typed bundle authorizes a sum."""
    if view is None:
        return "" if recommendation_payload(advice) else advice
    if built_bundles and view.bundles and not view.bundles_stale:
        show_sellers = any(
            line.attributes.get("商户") for option in view.bundles for line in option.lines
        )
        names = _variant_names(view.bundles, seller_shown_separately=show_sellers)
        return "\n\n".join(
            _bundle_summary(option, i, english, names, show_sellers)
            for i, option in enumerate(view.bundles, 1)
        )
    items = [
        item for block in view.blocks if isinstance(block, CatalogBlock) for item in block.items
    ]
    if view.comparison:
        # Price consistency and fallback prose must use the selected SKUs,
        # not the first products on the underlying page.
        indexed = {item.sku_id: item for item in items}
        if any(row.sku_id not in indexed for row in view.comparison.items):
            return ""
        items = [indexed[row.sku_id] for row in view.comparison.items]
    if recommendation_payload(advice) or (
        bind_catalog
        and items
        and (
            _MONEY.search(advice)
            or any(item.sku_id in advice or item.name in advice for item in items)
            or any(item.need_checks for item in items)
            or any(
                value and value in advice for item in items for value in item.attributes.values()
            )
        )
    ):
        return bound_recommendations(advice, items, english=english, budget_minor=budget_minor)
    if not advice or not items:
        return advice
    prices = {item.unit_price_minor for item in items}
    amounts = prices | {abs(a - b) for a in prices for b in prices if a != b}
    if budget_minor is not None:
        amounts.add(budget_minor)
    # The planner may echo an old variant from the preceding turn.
    # Prices alone cannot distinguish variants with the same price.
    listed = {item.sku_id.casefold() for item in items}
    referenced = {
        sku.casefold() for sku in re.findall(r"(?<![a-zA-Z0-9_-])SKU-[a-zA-Z0-9_-]+", advice, re.I)
    }
    # Validate a named product and its amount together, even when every
    # amount in the response happens to occur somewhere on this page.
    for row in advice.splitlines():
        amounts_in_row = _MONEY.findall(row)
        if len(amounts_in_row) == 1 and (index := catalog_row_index(row, items)) is not None:
            left, right = amounts_in_row[0]
            if Decimal((left or right).replace(",", "")) * 100 != items[index].unit_price_minor:
                return bound_recommendations("", items, english=english, budget_minor=budget_minor)
    if not referenced.issubset(listed) or any(
        Decimal((left or right).replace(",", "")) * 100 not in amounts
        for left, right in _MONEY.findall(advice)
    ):
        if view.comparison:
            # The structured comparison follows the summary and contains
            # exact prices, attributes and any missing data.
            if len(items) == 2:
                gap = abs(items[0].unit_price_minor - items[1].unit_price_minor)
                return ("Unit price difference: " if english else "两款单价相差 ") + _amount(gap)
            return ""
        eligible = [
            item
            for item in items
            if not item.requirement_conflicts
            and item.available_quantity
            and (budget_minor is None or item.unit_price_minor <= budget_minor)
        ][:3]
        if not eligible:
            return ""
        prices_text = " · ".join(
            f"{item.name} {_amount(item.unit_price_minor)}" for item in eligible
        )
        return ("Prices per item — " if english else "按单件比较，") + prices_text
    return align_catalog_rows(advice, items)


def shopping_budget(context: Any) -> tuple[int | None, Literal["added", "cart", "unknown"]]:
    """Read the typed amount and explicit scope captured by the model."""
    if not isinstance(context, dict):
        return None, "unknown"
    fields = context.get("fields")
    if not isinstance(fields, dict):
        return None, "unknown"
    scope_field = fields.get("budget_scope")
    raw_scope = (
        scope_field.get("value")
        if isinstance(scope_field, dict) and scope_field.get("source") == "explicit"
        else None
    )
    scope: Literal["added", "cart", "unknown"] = (
        "added" if raw_scope == "added" else "cart" if raw_scope == "cart" else "unknown"
    )
    budget_field = fields.get("budget")
    amount = context.get("budget_minor")
    if (
        not isinstance(budget_field, dict)
        or budget_field.get("source") != "explicit"
        or type(amount) is not int
        or amount < 0
    ):
        return None, scope
    return amount, scope


def require_bundle_budget(bundle: BundleOption, estimated_cart_minor: int) -> None:
    """Do not submit a preview known to exceed the stated spending limit."""
    if bundle.budget_minor is None:
        return
    scope = bundle.cart_preview.scope if bundle.cart_preview else "unknown"
    require_budget_amounts(bundle.budget_minor, scope, bundle.total_minor, estimated_cart_minor)


class BudgetError(ValidationError):
    def __init__(self, *, scope_ambiguous: bool = False) -> None:
        super().__init__(
            "请先确认预算仅针对新增商品还是整个购物车，再重新核算。"
            if scope_ambiguous
            else "方案超出预算，请调整商品或预算后重新核算。"
        )
        self.english = (
            "Please clarify whether your budget covers the added items or your entire cart, then recalculate."
            if scope_ambiguous
            else "This selection exceeds your budget. Adjust the items or budget and recalculate."
        )


def require_budget_amounts(budget: int, scope: str, added_minor: int, cart_minor: int) -> None:
    if scope == "unknown" and (added_minor <= budget) != (cart_minor <= budget):
        raise BudgetError(scope_ambiguous=True)
    if (cart_minor if scope == "cart" else added_minor) > budget:
        raise BudgetError()


def annotate_bundle_replacements(
    options: list[BundleOption], previous: list[BundleOption]
) -> list[BundleOption]:
    """Expose a before/after amount only for a uniquely identifiable one-line swap."""
    result: list[BundleOption] = []
    for option in options:
        new = {line.sku_id: line.quantity for line in option.lines}
        matches = []
        for old_option in previous:
            old = {line.sku_id: line.quantity for line in old_option.lines}
            retained = old.keys() & new.keys()
            removed = old.keys() - new.keys()
            added = new.keys() - old.keys()
            if (
                retained
                and len(removed) == len(added) == 1
                and all(old[sku] == new[sku] for sku in retained)
                and old[next(iter(removed))] == new[next(iter(added))]
            ):
                matches.append(old_option)
        if len(matches) == 1:
            amount = matches[0].total_minor
            option = option.model_copy(
                update={
                    "previous_total_minor": amount,
                    "replacement_delta_minor": option.total_minor - amount,
                }
            )
        result.append(option)
    return result


def build_bundle_options(
    candidates: list[CatalogItem],
    proposals: Any,
    budget_minor: int | None = None,
    *,
    cart: CartSnapshot | None = None,
    include_cart_preview: bool = False,
    budget_scope: Literal["added", "cart", "unknown"] = "unknown",
    label_english: bool | None = None,
) -> list[BundleOption]:
    """Resolve proposed SKU/quantity selections against the visible candidate snapshot.

    The result is a preview only: no cart mutation, reservation or quote occurs.
    The existing checkout flow re-reads prices and stock before a purchase.
    """
    if not isinstance(proposals, list) or not 1 <= len(proposals) <= 3:
        raise ValidationError("Provide one to three bundle options")
    by_sku = {item.sku_id: item for item in candidates}
    options: list[BundleOption] = []
    for proposal in proposals:
        if not isinstance(proposal, dict):
            raise ValidationError("Each bundle must be an object")
        label, selected = proposal.get("label"), proposal.get("lines")
        missing = proposal.get("missing", [])
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            raise ValidationError("Each bundle needs a short label")
        if not isinstance(selected, list) or not 1 <= len(selected) <= 10:
            raise ValidationError("Each bundle needs one to ten selected products")
        if (
            not isinstance(missing, list)
            or len(missing) > 8
            or any(
                not isinstance(value, str) or not value.strip() or len(value) > 80
                for value in missing
            )
        ):
            raise ValidationError("Missing items must be short descriptions")
        lines: list[BundleLine] = []
        seen: set[str] = set()
        for selection in selected:
            if not isinstance(selection, dict):
                raise ValidationError("Each bundle selection must be an object")
            sku, quantity = selection.get("sku_id"), selection.get("quantity")
            if not isinstance(sku, str) or sku not in by_sku:
                raise ValidationError(
                    "Bundle SKU is not among displayed candidates; search for that variant first"
                )
            if sku in seen:
                raise ValidationError(
                    "The same SKU appears twice; combine its quantities in one line"
                )
            if type(quantity) is not int or not 1 <= quantity <= 50:
                raise ValidationError("Bundle quantities must be whole numbers from 1 to 50")
            seen.add(sku)
            item = by_sku[sku]
            lines.append(
                BundleLine(
                    sku_id=sku,
                    name=item.name,
                    attributes=item.attributes,
                    quantity=quantity,
                    unit_price_minor=item.unit_price_minor,
                    subtotal_minor=item.unit_price_minor * quantity,
                    available_quantity=item.available_quantity,
                    max_order_quantity=item.max_order_quantity,
                    orderable=quantity <= min(item.available_quantity, item.max_order_quantity),
                )
            )
        total = sum(line.subtotal_minor for line in lines)
        preview = None
        if include_cart_preview:
            changes = calculate_cart_changes(
                cart,
                [CartEdit("add", line.sku_id, line.quantity) for line in lines],
                by_sku,
                validate_availability=False,
            )
            orderable = all(
                changes.after[line.sku_id.strip().upper()]
                <= min(
                    by_sku[line.sku_id].available_quantity, by_sku[line.sku_id].max_order_quantity
                )
                for line in lines
            )
            subject = (
                total
                if budget_scope == "added"
                else changes.after_minor
                if budget_scope == "cart"
                else None
            )
            preview = CartPreview(
                before_minor=changes.before_minor,
                delta_minor=changes.delta_minor,
                after_minor=changes.after_minor,
                scope=budget_scope,
                remaining_minor=budget_minor - subject
                if budget_minor is not None and subject is not None
                else None,
                orderable=orderable,
                changes=[
                    CartPreviewLine(
                        sku_id=sku,
                        before_qty=changes.before.get(sku, 0),
                        after_qty=changes.after.get(sku, 0),
                    )
                    for sku in dict.fromkeys([*changes.before, *changes.after])
                    if changes.before.get(sku, 0) != changes.after.get(sku, 0)
                ],
            )
        options.append(
            BundleOption(
                label=label.strip(),
                lines=lines,
                total_minor=total,
                budget_minor=budget_minor,
                within_budget=None if budget_minor is None else total <= budget_minor,
                missing=[value.strip() for value in missing],
                cart_preview=preview,
            )
        )
    if label_english is not None:
        variants = _variant_names(options)
        for index, option in enumerate(options, 1):
            prefix = f"Option {index}" if label_english else f"方案 {index}"
            names = " + ".join(variants.get(line.sku_id, line.name) for line in option.lines)
            option.label = f"{prefix} · {names}" if len(names) + len(prefix) + 3 <= 80 else prefix
    return options
