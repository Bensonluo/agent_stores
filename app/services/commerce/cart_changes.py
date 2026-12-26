"""Calculate explicit cart edits without changing a purchase."""

from dataclasses import dataclass
from typing import Literal

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import CartLineSelection, CartSnapshot, CatalogItem


@dataclass(frozen=True)
class CartEdit:
    operation: Literal["add", "set", "remove", "replace"]
    sku_id: str
    quantity: int
    replacement_sku_id: str | None = None


@dataclass(frozen=True)
class CartChanges:
    lines: list[CartLineSelection]
    before: dict[str, int]
    after: dict[str, int]
    before_minor: int
    after_minor: int

    @property
    def delta_minor(self) -> int:
        return self.after_minor - self.before_minor


def calculate_cart_changes(
    cart: CartSnapshot | None,
    edits: list[CartEdit],
    facts: dict[str, CatalogItem],
    *,
    validate_availability: bool = True,
) -> CartChanges:
    """Apply explicit edits and check changed SKU facts without doing any writes.

    Facts must be refreshed for each touched SKU, including the removed side of
    a replacement. Existing untouched prices remain the cart snapshot values.
    """

    def canonical(sku: str) -> str:
        if not isinstance(sku, str) or not sku.strip() or len(sku.strip()) > 64:
            raise ValidationError("商品规格不可用")
        return sku.strip().upper()

    if not edits or len(edits) > 50:
        raise ValidationError("需要提供一至五十项明确修改")
    before = {canonical(line.sku_id): line.quantity for line in cart.lines} if cart else {}
    if cart and len(before) != len(cart.lines):
        raise ValidationError("购物车商品规格重复")
    after = before.copy()
    prices = {canonical(line.sku_id): line.unit_price_minor for line in cart.lines} if cart else {}
    refreshed = {canonical(sku): item for sku, item in facts.items()}
    touched: set[str] = set()
    for edit in edits:
        sku = canonical(edit.sku_id)
        if type(edit.quantity) is not int or edit.quantity <= 0:
            raise ValidationError("商品数量须为正整数")
        if edit.operation not in {"add", "set", "remove", "replace"}:
            raise ValidationError("购物车修改方式不可用")
        if edit.operation == "add":
            after[sku] = after.get(sku, 0) + edit.quantity
            touched.add(sku)
        elif edit.operation == "set":
            if sku not in after:
                raise ValidationError("购物车中没有所选商品")
            after[sku] = edit.quantity
            touched.add(sku)
        else:
            if sku not in after or edit.quantity > after[sku]:
                raise ValidationError("购物车数量不足")
            after[sku] -= edit.quantity
            touched.add(sku)
            if after[sku] == 0:
                del after[sku]
            if edit.operation == "replace":
                target = canonical(edit.replacement_sku_id or "")
                if target == sku:
                    raise ValidationError("替换商品与原商品相同")
                after[target] = after.get(target, 0) + edit.quantity
                touched.add(target)
    if not after or len(after) > 50:
        raise ValidationError("修改后购物车须有一至五十种商品")
    for sku in touched:
        item = refreshed.get(sku)
        if item is None or canonical(item.sku_id) != sku:
            raise ValidationError("商品资料已变化，请重新核算")
        prices[sku] = item.unit_price_minor
        if (
            validate_availability
            and sku in after
            and after[sku] > min(item.available_quantity, item.max_order_quantity)
        ):
            raise ValidationError("商品数量超过当前库存或限购")
    before_minor = sum(line.subtotal_minor for line in cart.lines) if cart else 0
    after_minor = sum(prices[sku] * quantity for sku, quantity in after.items())
    return CartChanges(
        lines=[CartLineSelection(sku_id=sku, quantity=quantity) for sku, quantity in after.items()],
        before=before,
        after=after,
        before_minor=before_minor,
        after_minor=after_minor,
    )
