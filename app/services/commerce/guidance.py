"""Bounded, advisory merchandising hints. Never authorize writes or relax a filter."""

import re
from typing import TYPE_CHECKING, Any

from app.models.schemas.commerce import (
    CatalogCategory,
    CatalogFilters,
    CatalogTaxonomy,
    RankingHint,
)
from app.services.commerce.shopping_needs import _saved

if TYPE_CHECKING:
    from app.services.commerce.service import PurchaseService

# Only add a soft mapping if the corresponding axis exists in this catalog.
# Numeric specifications and model-supplied mappings take precedence.
_USE = (
    ("monitor", r"高刷|打游戏|电竞|\bgaming\b|high refresh", "刷新率", ("165Hz", "144Hz")),
    ("monitor", r"写代码|编程|高清办公|\bcoding\b|programming", "分辨率", ("4K", "2K")),
)
_ALIASES = {
    "color": "颜色",
    "brand": "品牌",
    "size": "尺寸",
    "resolution": "分辨率",
    "refresh_rate": "刷新率",
}


def ranking_hints(
    message: str,
    context: Any,
    categories: list[CatalogCategory],
    filters: CatalogFilters | None,
    saved: dict[str, str] | None = None,
) -> list[RankingHint]:
    hints = []
    blocked = set(filters.attributes if filters else {})
    axes = {(c.category_id, a.name): a.allowed_values for c in categories for a in c.attributes}
    needs = _saved(context)

    def add(cid, attr, values, source, avoid=()):
        allowed = axes.get((cid, attr), [])
        if attr in blocked or len(hints) >= 8 or not allowed:
            return
        keep = [v for v in values if v in allowed][:8]
        avoid = [v for v in avoid if v in allowed][:8]
        if keep or avoid:
            hints.append(
                RankingHint(category=cid, attribute=attr, prefer=keep, avoid=avoid, source=source)
            )

    for n in needs:
        if n.kind != "requirement":
            add(n.category_id, n.attribute, n.preferred, "task", n.avoid)
    addressed = {(n.category_id, n.attribute) for n in needs}
    for cid, pattern, attr, values in _USE:
        match = re.search(pattern, message, re.I)
        if (
            match
            and (cid, attr) not in addressed
            and not re.search(
                r"(?:不|别|无|没|不要|不用|不想|不需要|not|no|without|don't).{0,6}$",
                message[: match.start()],
                re.I,
            )
            and not any(v.lower() in message.lower() for v in axes.get((cid, attr), []))
        ):
            add(cid, attr, values, "use")
            addressed.add((cid, attr))
    focus = {c.category_id for c in categories if c.name in message}
    if re.search(r"忘掉|忘记|不沿用|不参考|忽略.{0,4}偏好|forget|ignore.{0,12}pref", message, re.I):
        return hints
    for key, value in (saved or {}).items():
        cid, _, raw = key.rpartition(".")
        attr = _ALIASES.get(raw, raw)
        for (category, axis), allowed in axes.items():
            if focus and category not in focus:
                continue
            if (cid and category != cid) or attr != axis or (category, axis) in addressed:
                continue
            if axis in message or any(v.casefold() in message.casefold() for v in allowed):
                continue
            add(category, axis, [value], "saved")
    return hints


def guided_context(message, context, hints):
    """Supplement the current read only. Do not persist an inferred visitor constraint."""
    rows = list(_saved(context))
    for h in hints:
        if (
            h.source != "use"
            or len(rows) >= 8
            or any(n.category_id == h.category and n.attribute == h.attribute for n in rows)
        ):
            continue
        match = next(
            (
                m
                for category, pattern, attr, _ in _USE
                if (category, attr) == (h.category, h.attribute)
                and (m := re.search(pattern, message, re.I))
            ),
            None,
        )
        if match:
            from app.models.schemas.commerce import ShoppingNeed

            rows.append(
                ShoppingNeed(
                    category_id=h.category,
                    attribute=h.attribute,
                    evidence=match.group(),
                    kind="purpose",
                    preferred=h.prefer,
                )
            )
    return {**(context or {}), "needs": [n.model_dump() for n in rows]} if rows else context


async def explain_empty(service, owner, view, query, filters):
    """One read-only counterfactual. Keep seller, specifications and availability fixed."""
    from app.models.schemas.commerce import CatalogBlock

    if filters is None or filters.max_price_minor is None or not filters.in_stock:
        return None
    if (
        not query.strip()
        or view.stage != "shopping"
        or any(b.items for b in view.blocks if isinstance(b, CatalogBlock))
    ):
        return None
    try:
        probe = await service.search(
            owner,
            view.purchase_id,
            query,
            filters=filters.model_copy(update={"max_price_minor": None}),
            sort="price_asc",
            page_size=1,
        )
    except Exception:
        return None
    for b in probe.blocks:
        if isinstance(b, CatalogBlock) and b.items:
            candidate = b.items[0]
            if (
                candidate.available_quantity > 0
                and candidate.unit_price_minor > filters.max_price_minor
            ):
                return "budget"
    return None


class TurnCatalog:
    """One per request. Never cache price, stock, failed reads or another visitor's data."""

    def __init__(self, service: "PurchaseService", owner: int) -> None:
        self.service = service
        self.owner = owner
        self.full: CatalogTaxonomy | None = None
        self.previous_category: str | None = None

    async def read(self, ids: set[str] | None = None) -> CatalogTaxonomy:
        if not ids:
            if self.full is None:
                self.full = await self.service.discover_catalog(self.owner)
            return self.full
        if self.full:
            found = [c for c in self.full.categories if c.category_id in ids]
            if len(found) == len(ids):
                return CatalogTaxonomy(categories=found)
        return await self.service.discover_catalog(self.owner, category_ids=ids)

    async def brief(self, message: str, *, require_cue: bool = True) -> dict[str, Any] | None:
        import asyncio

        if require_cue and not re.search(
            r"偏好|用途|主要用|推荐|选购|预算|以内|最多|只要|必须是|不(?:能)?超过|价格|库存|prefer|recommend|under|price|stock",
            message,
            re.I,
        ):
            return None
        try:
            async with asyncio.timeout(1.5):
                taxonomy = await self.read()
            # A visitor can set aside one category before requesting another.
            # Ignore only an explicit dismissal, never a comparison or bundle.
            active = re.sub(r"^\s*[^，,。！？、和与]{2,32}(?:先)?不看了[。！,，]", "", message)
            selected = [c for c in taxonomy.categories if c.name in active]
            if len(selected) != 1:
                return None
            cat = selected[0]
            data = {a.name: a.allowed_values for a in cat.attributes if len(a.allowed_values) <= 16}
            if not data or sum(len(k) + sum(map(len, v)) for k, v in data.items()) > 640:
                return None
            return {"category_id": cat.category_id, "name": cat.name, "attributes": data}
        except Exception:
            return None
