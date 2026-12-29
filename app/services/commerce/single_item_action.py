"""Validate an explicitly selected product against the last displayed snapshot."""

import re
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from app.core.exceptions import ConflictError, ValidationError
from app.models.database.message import Message
from app.models.enums.message import MessageRole
from app.models.schemas.commerce import (
    CartBlock,
    CatalogBlock,
    CatalogItem,
    CommerceView,
    RequirementCondition,
    RequirementConflict,
)
from app.services.commerce import supply
from app.services.commerce.bundles import build_bundle_options, shopping_budget
from app.services.commerce.shopping_needs import recheck_needs

if TYPE_CHECKING:
    from app.services.commerce.conversation import CommerceConversation


def is_category_goal(evidence: str, category_name: str) -> bool:
    """The entire goal must identify one category, not a single SKU or a bundle."""
    pattern = (
        r"\s*(?:(?:请)?(?:推荐|选购|买|购买|查找|比较|想买|想要|要|寻找)\s*"
        r"(?:(?:一副|一个|一台|一把|一件|一些|两款)\s*)?)?" + re.escape(category_name) + r"\s*"
    )
    return re.fullmatch(pattern, evidence, re.IGNORECASE) is not None


def carry_requirement_conflicts(
    previous: CatalogItem, live: CatalogItem, context: Any
) -> CatalogItem:
    """Retain a warning only while its evidence and live catalog fact still hold."""
    fields = context.get("fields", {}) if isinstance(context, dict) else {}
    requirement = fields.get("must_have", {}) if isinstance(fields, dict) else {}
    evidence = (
        requirement.get("evidence")
        if isinstance(requirement, dict) and requirement.get("source") == "explicit"
        else None
    )
    if not isinstance(evidence, str):
        evidence = ""
    affirmative = not re.search(
        r"不|没|无(?!线)|非|免|或|还是|\b(?:no|not|without|don't|dont|or|either)\b",
        evidence,
        re.IGNORECASE,
    )
    goal = fields.get("goal") if isinstance(fields, dict) else None
    goal_evidence = (
        goal.get("evidence", "")
        if isinstance(goal, dict) and goal.get("source") == "explicit"
        else ""
    )

    def scope_still_proven(check: Any) -> bool:
        if check.scope_sku_id != live.sku_id or check.scope_goal_evidence is None:
            return False
        if check.scope_category_id is not None and check.scope_category_id != live.category_id:
            return False
        if goal_evidence == check.scope_goal_evidence:
            return True
        if not isinstance(goal_evidence, str) or not check.scope_category_name:
            return False
        # A changed wording retains a binding only when the new explicit goal
        # independently identifies that same category as its entire target.
        return is_category_goal(goal_evidence, check.scope_category_name)

    # A condition is saved even for a previously matching or missing value,
    # so changes in either direction can be evaluated against the same evidence.
    conditions = [
        condition
        for condition in previous.requirement_conditions
        if affirmative and condition.evidence in evidence and scope_still_proven(condition)
    ]
    checks: Sequence[RequirementCondition | RequirementConflict] = conditions or [
        conflict
        for conflict in previous.requirement_conflicts
        if affirmative and conflict.evidence in evidence and scope_still_proven(conflict)
    ]
    conflicts = [
        RequirementConflict(
            attribute=check.attribute,
            expected=check.expected,
            actual=live.attributes[check.attribute],
            evidence=check.evidence,
            allowed_values=check.allowed_values,
            scope_sku_id=check.scope_sku_id,
            scope_category_id=check.scope_category_id,
            scope_category_name=check.scope_category_name,
            scope_goal_evidence=check.scope_goal_evidence,
        )
        for check in checks
        if isinstance(live.attributes.get(check.attribute), str)
        and 0 < len(live.attributes[check.attribute]) <= 128
        and live.attributes[check.attribute].strip().casefold()
        not in {value.strip().casefold() for value in check.allowed_values}
    ]
    fit = recheck_needs(previous, live, context)
    # A verified search restriction can outlive the original page. Reproject
    # it into the existing review mechanism when the provider changes a SKU.
    # Semantic suitability alone must never create a checkout condition.
    for hint in fit:
        if (
            hint.basis != "literal"
            or hint.kind != "requirement"
            or not hint.preferred
            or any(row.attribute == hint.attribute for row in checks)
            or len(conditions) >= 8
            or len(conflicts) >= 8
        ):
            continue
        expected = " / ".join(hint.preferred)
        if len(expected) > 128:
            continue
        condition = RequirementCondition(
            attribute=hint.attribute,
            expected=expected,
            evidence=hint.evidence,
            allowed_values=hint.preferred,
            scope_sku_id=live.sku_id,
            scope_category_id=live.category_id,
        )
        conditions.append(condition)
        if hint.status == "conflict" and hint.actual and len(hint.actual) <= 128:
            conflicts.append(RequirementConflict(**condition.model_dump(), actual=hint.actual))
    return live.model_copy(
        update={
            "requirement_conflicts": conflicts,
            "requirement_conditions": conditions,
            "need_checks": fit,
        }
    )


async def latest_shopping_snapshot(
    conversation: "CommerceConversation", session_id: int
) -> tuple[int | None, CommerceView | None]:
    async with conversation.coordinator.sessions() as db:
        rows = (
            await db.scalars(
                select(Message)
                .where(Message.session_id == session_id, Message.role == MessageRole.ASSISTANT)
                .order_by(Message.id.desc())
                .limit(100)
            )
        ).all()
    for row in rows:
        raw = (row.message_metadata or {}).get("commerce_ui")
        if isinstance(raw, dict):
            with suppress(ValueError):
                return row.id, CommerceView.model_validate(raw)
            return row.id, None
    return None, None


def candidate_page_origin(
    current: CommerceView, action: dict[str, Any], selected_count: int
) -> int | None:
    """Retain a single page reference only while narrowing the same purchase."""
    if current.stage not in {"shopping", "cart", "quoted"} or current.purchase_id != action.get(
        "purchase_id"
    ):
        return None
    if current.candidate_page_message_id is not None:
        return current.candidate_page_message_id
    shown = {
        item.sku_id
        for block in current.blocks
        if isinstance(block, CatalogBlock)
        for item in block.items
    }
    return action.get("message_id") if len(shown) > selected_count else None


async def validate_shopping_snapshot(
    conversation: "CommerceConversation",
    session_id: int,
    current: CommerceView | None,
    action: dict[str, Any],
    *,
    allow_unpaid: bool = False,
) -> CommerceView:
    if current is None or (
        current.stage not in {"shopping", "cart", "quoted"}
        and not (allow_unpaid and current.stage == "awaiting_payment")
    ):
        raise ConflictError("当前购买状态已变化，请重新选购。")
    previous_id, previous = await latest_shopping_snapshot(conversation, session_id)
    if (
        previous is None
        or previous_id != action.get("message_id")
        or current.purchase_id != action.get("purchase_id")
        or previous.purchase_id != current.purchase_id
        or previous.version != action.get("version")
        or current.version != action.get("version")
    ):
        raise ConflictError("商品或购物车已变化，请重新查看。")
    return previous


async def restore_candidates(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    current: CommerceView | None,
    action: dict[str, Any],
) -> CommerceView:
    """Only the active message can refer back to a page. Never accept a client list."""
    latest = await validate_shopping_snapshot(conversation, session_id, current, action)
    origin = latest.candidate_page_message_id
    if origin is None:
        raise ConflictError("没有可返回的候选列表，请重新搜索。")
    restored = await conversation.contextual_view(
        session_id, current, owner=owner, candidate_page_id=origin
    )
    if restored is None:
        raise ConflictError("原候选列表暂不可用或需求已变化，请重新搜索。")
    return restored.model_copy(
        update={"candidate_page_message_id": None, "replacement_preview": None}
    )


async def validate_displayed_items(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    current: CommerceView | None,
    action: dict[str, Any],
    skus: list[str],
    *,
    allow_unpaid: bool = False,
) -> list[CatalogItem]:
    previous = await validate_shopping_snapshot(
        conversation, session_id, current, action, allow_unpaid=allow_unpaid
    )
    shown = {
        item.sku_id: item
        for block in previous.blocks
        if isinstance(block, CatalogBlock)
        for item in block.items
    }
    if (
        not skus
        or len(skus) > 3
        or len(set(skus)) != len(skus)
        or any(sku not in shown for sku in skus)
    ):
        raise ValidationError("请选择当前展示的商品。")
    items = [await conversation.purchases.port.get_product(owner, sku) for sku in skus]
    if any(item.sku_id != sku for item, sku in zip(items, skus, strict=True)):
        raise ValidationError("商品资料不可用，请重新查看。")
    if not all(supply.eligible(item) for item in items):
        raise ConflictError("该商品不在当前货源范围，请重新查询。")
    if any(item.attributes != shown[item.sku_id].attributes for item in items):
        raise ConflictError("商品规格已变化，请重新搜索并核对。")
    context = await conversation._shopping_context(owner, session_id)
    return [carry_requirement_conflicts(shown[item.sku_id], item, context) for item in items]


async def preview_single_item(
    conversation: "CommerceConversation",
    owner: int,
    session_id: int,
    current: CommerceView | None,
    action: dict[str, Any],
) -> CommerceView:
    """Prepare one read-only option, with no cart write or implicit purchase."""
    sku, quantity = action.get("sku_id"), action.get("quantity")
    if not isinstance(sku, str) or type(quantity) is not int or not 1 <= quantity <= 50:
        raise ValidationError("请选择商品和正整数数量。")
    item = (
        await validate_displayed_items(
            conversation, owner, session_id, current, action, [sku], allow_unpaid=True
        )
    )[0]
    assert current is not None
    if current.stage == "awaiting_payment":
        current = await conversation.purchases.start_after_unpaid(
            owner, current.purchase_id, current.version
        )
    cart = next((block.cart for block in current.blocks if isinstance(block, CartBlock)), None)
    context = await conversation._shopping_context(owner, session_id)
    budget, scope = shopping_budget(context)
    if budget is None:
        # Existing historical shopping contexts predate the typed budget field;
        # a matching, unexpired prior option supplies the same known amount.
        from app.services.commerce.conversation import _same_shopping_needs

        _, previous = await latest_shopping_snapshot(conversation, session_id)
        if (
            previous
            and previous.bundles
            and _same_shopping_needs(previous.bundles_context, context)
        ):
            budget = previous.bundles[0].budget_minor
    options = build_bundle_options(
        [item],
        [{"label": item.name, "lines": [{"sku_id": sku, "quantity": quantity}]}],
        budget,
        cart=cart,
        include_cart_preview=True,
        budget_scope=scope,
    )
    return current.model_copy(
        update={
            "blocks": [
                CatalogBlock(items=[item], total_estimate=1),
                *[block for block in current.blocks if not isinstance(block, CatalogBlock)],
            ],
            "bundles": options,
            "candidate_page_message_id": candidate_page_origin(current, action, 1),
            "bundles_context": context,
            "bundles_stale": False,
            "comparison": None,
        }
    )
