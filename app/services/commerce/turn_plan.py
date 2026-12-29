"""Bounded visitor task composition. Plans describe reads and never grant authority."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Literal

from app.services.commerce.visitor_routing import (
    browsing_with_budget,
    discovery_request,
    explicit_order_lookup,
    independent_reads_allowed,
    read_only_service,
)
from app.services.dialogue.tools import ToolRegistry

if TYPE_CHECKING:
    from app.services.commerce.conversation import CommerceRouteDecision


@dataclass(frozen=True)
class OrderRead:
    kind: Literal["recent_orders", "order_status"]
    evidence: str
    target: str | None = None


@dataclass(frozen=True)
class TurnPlan:
    decision: CommerceRouteDecision
    primary: str
    order_read: OrderRead | None = None

    @property
    def steps(self) -> tuple[str, ...]:
        """Dependency order only. Never send text or order identifiers to traces."""
        d = self.decision
        if d.route == "support":
            return ("support",)
        policy = bool(d.policy_question or d.policy_topic or d.policy_topics)
        if d.order_list_only:
            tasks = ["recent_orders"]
        elif not self.order_read and explicit_order_lookup(self.primary):
            tasks = ["order_status"]
        elif d.route != "mixed" and policy:
            tasks = []
        elif d.guidance or d.price_watch_only or d.capability_overview_only:
            tasks = ["guidance"]
        else:
            tasks = ["shopping"]
        if policy:
            if d.policy_relation == "required":
                tasks.insert(0, "policy_gate")
            else:
                tasks.append("policy")
        if self.order_read:
            tasks.append(self.order_read.kind)
        return tuple(tasks)

    def catalog_tools(self, tools: ToolRegistry) -> ToolRegistry:
        """Separate capability set, enforced at execution as well as in the prompt."""
        if not self.order_read and self.decision.catalog is None:
            return tools
        allowed = {
            "commerce_discover_catalog",
            "commerce_graph_context",
            "commerce_search_products",
            "commerce_get_product",
            "commerce_compare_products",
            "commerce_build_bundles",
            "commerce_update_shopping_context",
        }
        subset = ToolRegistry()
        for tool in tools.exportable_tools():
            if tool.name in allowed:
                subset.register(tool)
        return subset


def split_order_read(message: str) -> tuple[str, OrderRead | None]:
    """Lift a single independent order read out of a catalog request.

    Keep the primary spans intact (including any policy prerequisites). Multiple
    targets, uncertain boundaries and changes stay with the original router.
    """
    if not re.search(r"订单|\borders?\b", message, re.I) or not independent_reads_allowed(message):
        return message, None
    parts = list(
        islice(
            re.finditer(
                r"(?:^|[，,。；;！!？?\n]|\band\s+|同时|顺便|另外)"
                r"(?P<clause>(?:(?![，,。；;！!？?\n]|\band\s+|同时|顺便|另外).)+)",
                message,
                re.I,
            ),
            9,
        )
    )
    if not 2 <= len(parts) <= 8:
        return message, None
    found: list[tuple[int, int, OrderRead]] = []
    for match in parts:
        clause = match["clause"].strip()
        read = read_only_service(clause)
        if read and read.order_list and not read.topics and not read.physical_access:
            order = OrderRead("recent_orders", clause)
        elif (target := explicit_order_lookup(clause)) and not re.search(
            r"退款|退货|政策|支付|付款|推荐|选购|对比|比较|不要|不用|别|\b(?:policy|refund|payment|recommend|compare)\b",
            clause,
            re.I,
        ):
            order = OrderRead("order_status", clause, target)
        else:
            continue
        found.append((match.start(), match.end(), order))
    if len(found) != 1:
        return message, None
    start, end, order = found[0]
    if start == 0:
        rest = re.sub(
            r"^(?:[，,。；;！!？?\s]+|and\s+|同时|顺便|另外)+", "", message[end:], flags=re.I
        )
    else:
        rest = (message[:start] + message[end:]).strip()
    if (
        not rest
        or read_only_service(rest)
        or explicit_order_lookup(rest)
        or not (
            discovery_request(rest)
            or browsing_with_budget(rest)
            or re.search(r"比较|对比|\bcompare\b", rest, re.I)
        )
    ):
        return message, None
    return rest, order
