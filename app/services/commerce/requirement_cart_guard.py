"""Prevent conversational cart edits from silently overriding known conflicts."""

from typing import Any

from app.core.exceptions import ValidationError
from app.models.schemas.commerce import CatalogBlock, CommerceView
from app.services.commerce.single_item_action import carry_requirement_conflicts


async def require_review_for_conflicting_additions(
    service: Any,
    owner: int,
    purchase: CommerceView,
    sources: list[CommerceView],
    before: dict[str, int],
    after: dict[str, int],
    context: dict[str, Any] | None,
    *,
    english: bool = False,
) -> None:
    """Check only known conflicts on newly added quantities in the latest view.

    The panel has its own explicit acknowledgement flow. A language-model cart
    edit cannot carry that UI acknowledgement, so direct the visitor to the
    panel when a verified conflict exists. Unknown specifications remain unknown.
    """
    additions = {sku.upper() for sku, qty in after.items() if qty > before.get(sku, 0)}
    if not additions or not context:
        return
    source = next(
        (
            source
            for source in sources
            if source.purchase_id == purchase.purchase_id
            and source.version == purchase.version
            and any(isinstance(block, CatalogBlock) for block in source.blocks)
        ),
        None,
    )
    if source is None:
        return
    items = [
        item
        for block in source.blocks
        if isinstance(block, CatalogBlock)
        for item in block.items
        if item.sku_id.upper() in additions
        and (
            item.requirement_conditions
            or item.requirement_conflicts
            or any(check.basis == "literal" for check in item.need_checks)
        )
    ]
    warnings: list[str] = []
    for item in items[:10]:
        live = await service.port.get_product(owner, item.sku_id)
        checked = carry_requirement_conflicts(item, live, context)
        for conflict in checked.requirement_conflicts[:8]:
            warnings.append(
                f"{item.name}: {conflict.attribute} requested {conflict.expected}, listed {conflict.actual}"
                if english
                else f"{item.name}：{conflict.attribute} 你要求 {conflict.expected}，商品标注 {conflict.actual}"
            )
    if warnings:
        raise ValidationError(
            (
                "An item may conflict with your requirements. Check the acknowledgement box on its product or combination card before continuing: "
                if english
                else "商品与必要条件可能不一致，请在商品或方案卡勾选已核对差异后再继续："
            )
            + "；".join(warnings[:10])
        )
