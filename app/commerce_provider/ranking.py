"""Bounded mixed ranking with optional query-specific reranking of existing offers."""

from __future__ import annotations

from collections import defaultdict
from heapq import heappop, heappush
from typing import TYPE_CHECKING

from app.models.schemas.commerce import CatalogFilters, CatalogItem

if TYPE_CHECKING:
    from app.commerce_provider.catalog import VirtualCatalog

Entry = tuple[int, int, int]


def relevance(
    query: str,
    tokens: list[str],
    filters: CatalogFilters,
    name: str,
    sku: str,
    price: int,
    available: int,
) -> tuple[int, list[str]]:
    # Hard constraints were applied by the catalog before we get here. A cheap
    # item cannot outrank an exact in-stock name, even after diversification.
    score = 0
    reasons = []
    title = name.casefold()
    if query and query in (title, sku.casefold()):
        score += 100
        reasons.append("exact")
    elif tokens and all(t in title for t in tokens):
        score += 32
        reasons.append("title")
    elif any(t in title for t in tokens):
        score += 15
    if filters.attributes:
        reasons.append("attributes")
    if filters.max_price_minor:
        # At most 8 points for headroom. A budget is a ceiling, not a target.
        score += 8 * (filters.max_price_minor - price) // filters.max_price_minor
        reasons.append("budget")
    if available > 0:
        score += 200 + min(available, 3)
        reasons.append("stock")
    return score, reasons


def mixed_prefix(
    catalog: VirtualCatalog,
    query: str,
    tokens: list[str],
    filters: CatalogFilters,
    merchants: list[CatalogItem],
    generated: list[Entry],
    limit: int,
):
    """Compare the best offer per store with the next virtual candidate.

    The previous winner incurs a small penalty on the next slot. Only a prefix
    is needed for paging. Never materialize the whole virtual candidate pool.
    """
    query = query.strip().casefold()
    queues = defaultdict(list)
    signals = {}
    for i, item in enumerate(merchants):
        key = -i - 1
        score, signals[key] = relevance(
            query,
            tokens,
            filters,
            item.name,
            item.sku_id,
            item.unit_price_minor,
            item.available_quantity,
        )
        store = item.attributes.get("商户", "demo-store")
        queues[store].append((-score, item.unit_price_minor, item.sku_id, key))
    # Tie breaks are independent of insertion order and page size.
    candidates = []
    for store, queue in queues.items():
        queue.sort(reverse=True)
        score, price, sku, key = queue.pop()
        heappush(candidates, (score, 0, price, sku, store, (key, price, 0)))

    pos = 0

    def enqueue_virtual():
        nonlocal pos
        if pos >= len(generated):
            return
        entry = generated[pos]
        pos += 1
        n, price, delta = entry
        name = catalog._describe(*catalog.decompose(n))[0]
        score, signals[n] = relevance(
            query,
            tokens,
            filters,
            name,
            catalog.sku_id(n),
            price,
            catalog._base_availability(n) + delta,
        )
        # A tie goes to a listed item; the virtual stream keeps its own diversity order.
        heappush(candidates, (-score, 1, price, "", "", entry))

    enqueue_virtual()
    previous = None
    result = []
    while candidates and len(result) < limit:
        best = heappop(candidates)
        if best[4] == previous and candidates and best[0] + 12 > candidates[0][0]:
            best, deferred = heappop(candidates), best
            heappush(candidates, deferred)
        _, virtual, _, _, store, entry = best
        previous = store
        result.append(entry)
        if virtual:
            enqueue_virtual()
        elif queues[store]:
            score, price, sku, key = queues[store].pop()
            heappush(candidates, (score, 0, price, sku, store, (key, price, 0)))
    return result, signals


# Each query has one bounded shortlist, independent of its visible page size.
SHORTLIST = 32
RECALL_WINDOW = 96


def shortlist_order(items: list[CatalogItem], filters: CatalogFilters, query: str) -> list[int]:
    """Reserve lexical, task and preference lanes in one filtered catalog snapshot.

    Fill unused slots from the existing stream, then append non-selected items
    in their original order so pagination can never skip a variant.
    """
    identity = query.strip().casefold()
    lexical = list(range(len(items)))
    task = [0] * len(items)
    personal = [0] * len(items)
    exact = set()
    for i, item in enumerate(items):
        if identity in (item.name.casefold(), item.sku_id.casefold()):
            exact.add(i)
        for hint in filters.boosts:
            if hint.category != item.category_id:
                continue
            actual = item.attributes.get(hint.attribute)
            vote = int(actual in hint.prefer) - int(actual in hint.avoid)
            if hint.source == "saved":
                personal[i] += vote
            else:
                task[i] += vote * (16 if hint.source == "task" else 1)
    picked = set(lexical[: SHORTLIST // 2])

    def select(scores):
        hits = (
            i for i in lexical if i not in picked and items[i].available_quantity and scores[i] > 0
        )
        picked.update(sorted(hits, key=lambda i: -scores[i])[: SHORTLIST // 4])

    select(task)
    select(personal)
    for i in lexical:
        if len(picked) >= SHORTLIST:
            break
        picked.add(i)

    def key(i):
        return (items[i].available_quantity <= 0, i not in exact, -task[i], -personal[i], i)

    return sorted(picked, key=key) + [i for i in lexical if i not in picked]
