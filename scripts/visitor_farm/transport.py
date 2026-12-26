"""Fresh guest per journey, same SSE receipts and click payloads as both frontends."""

import asyncio
import json
import re
import time
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import httpx

from .cases import Journey, Turn

ROOT = "http://127.0.0.1:18080"
BASE = ROOT + "/api/v1/guest/"
Row = dict[str, Any]


class Interrupted(Exception):
    """A short diagnostic code. Never propagate raw network exceptions."""


class Blocked(Exception):
    """The prior response did not offer the requested UI control."""


def decode(text: str, scope: Row, *, observed: Row | None = None) -> tuple[str, Row, int, Row]:
    parts: list[str] = []
    receipt: Row = {}
    trace: Row = {}
    if observed is not None:
        observed["trace"] = trace
    citations = 0
    done = False
    for frame in text.replace("\r\n", "\n").split("\n\n"):
        lines = frame.split("\n")
        event = next((s[6:].strip() for s in lines if s.startswith("event:")), "message")
        data = "\n".join(s[5:].removeprefix(" ") for s in lines if s.startswith("data:"))
        if not data:
            continue
        if event == "message":
            if data == "[DONE]":
                done = True
                break
            if data in ("[STREAM_ERROR]", "[CONVERSATION_BUSY]"):
                raise Interrupted(trace.get("error") or data.strip("[]"))
            if receipt:
                raise Interrupted("answer_after_receipt")
            parts.append(data)
            if observed is not None:
                observed["answer"] = scrub("".join(parts))
        elif event == "completion":
            if receipt or not parts:
                raise Interrupted("receipt_order")
            receipt = json.loads(data)
        elif event == "citations":
            sources = json.loads(data).get("citations", [])
            citations = len(sources)
            topics = [
                s["faq_id"]
                for s in sources
                if isinstance(s, dict)
                and re.fullmatch(r"guest_[a-z_]{1,64}", str(s.get("faq_id", "")))
            ]
            if topics:
                trace["faq_topics"] = topics[:5]
        elif event == "trace":
            t = json.loads(data)
            detail = t.get("detail") or {}
            if t.get("stage") == "cs.pipeline" and detail.get("route"):
                trace["route"] = detail["route"]
            if t.get("stage") == "cs.intent" and re.fullmatch(
                r"[a-z_]{1,48}", str(detail.get("intent", ""))
            ):
                if detail.get("router"):
                    trace["route"] = detail["intent"]
                    if detail["router"] in (
                        "rule_fallback",
                        "provider",
                        "approval_action",
                        "order_action",
                        "shopping_action",
                    ):
                        trace["router"] = detail["router"]
                else:
                    trace["intent"] = detail["intent"]
            if t.get("status") == "error":
                trace["error"] = detail.get("error_type", "stage_error")
            if t.get("stage") in (
                "cs.direct",
                "cs.agent",
                "cs.generation",
                "cs.faq",
                "cs.retrieval",
                "cs.cache",
                "cs.tool",
            ):
                trace[t["stage"]] = t["status"]
    if not done or not "".join(parts).strip():
        raise Interrupted("incomplete_stream")
    if (
        receipt.get("session_id") != scope["session_id"]
        or receipt.get("session_key") != scope["expected_session_key"]
        or not receipt.get("message_id")
        or receipt.get("status") != "completed"
    ):
        raise Interrupted("invalid_receipt")
    return "".join(parts), receipt, citations, trace


def items(ui: Row) -> list[Row]:
    return [
        i for block in ui.get("blocks", []) if block["type"] == "catalog" for i in block["items"]
    ]


def selectable(plan: Row, ui: Row) -> bool:
    # Like ShoppingPanel, never silently accept a conflict or an ambiguous budget.
    preview = plan.get("cart_preview") or {}
    if (
        plan.get("missing")
        or not preview.get("orderable", True)
        or (preview.get("remaining_minor") or 0) < 0
    ):
        return False
    budget = plan.get("budget_minor")
    if (
        budget is not None
        and preview.get("scope") == "unknown"
        and max(plan["total_minor"], preview["after_minor"]) > budget
    ):
        return False
    if plan.get("within_budget") is False or not plan.get("lines"):
        return False
    excluded = {i["sku_id"] for i in items(ui) if i.get("requirement_conflicts")}
    # This driver doesn't acknowledge policy exceptions or click past a missing source.
    if (ui.get("shopping_context") or {}).get("policy_requirement"):
        return False
    excluded.update(i["sku_id"] for i in ui.get("policy_checks", []) if i["status"] != "met")
    return all(i.get("orderable") and i["sku_id"] not in excluded for i in plan["lines"])


def controls(turn: Turn, receipt: Row, target: str | None) -> Row:
    action = turn.action
    if action is None:
        return {}
    ui = receipt.get("ui") or {}
    if not ui or ui.get("mode") != "mock" or ui["purchase_id"] != target:
        raise Blocked("no_current_card")
    if action == "policy" or (action == "refund" and ui.get("stage") == "paid"):
        return {
            "order_action": {
                "action": "request_full_refund" if action == "refund" else "view_return_policy",
                "purchase_id": target,
            }
        }
    if action == "refund":
        raise Blocked("missing_refund")
    if action == "checkout":
        cart = ui["stage"] == "cart" and any(
            b.get("cart", {}).get("lines") for b in ui.get("blocks", [])
        )
        if (
            (not cart and ui["stage"] != "quoted")
            or ui.get("approval")
            or any(b.get("blocked_approval_reason") for b in ui.get("blocks", []))
        ):
            raise Blocked("missing_checkout")
        return {
            "order_action": {
                "action": "refresh_quote",
                "purchase_id": target,
                "purchase_version": ui["version"],
            }
        }
    if action in ("order", "pay"):
        approval = ui.get("approval") or {}
        expected = "confirm_order" if action == "order" else "confirm_payment"
        if approval.get("action") != expected or approval.get("purchase_id") != target:
            raise Blocked("missing_" + expected)
        return {
            "approval_action": {
                k: approval[k]
                for k in (
                    "action",
                    "purchase_id",
                    "purchase_version",
                    "generation",
                    "quote_hash",
                    "total_minor",
                    "currency",
                )
            }
        }
    if not receipt.get("message_id"):
        raise Blocked("no_current_message")
    args: Row = {
        "purchase_id": target,
        "version": ui["version"],
        "message_id": receipt["message_id"],
    }
    choices = [
        i
        for i in items(ui)
        if not i.get("requirement_conflicts") and i.get("available_quantity", 0) > 0
    ]
    if action == "compare" and len(choices) >= 2:
        args.update(action="compare_items", sku_ids=[i["sku_id"] for i in choices[:2]])
    elif action == "preview" and choices:
        args.update(action="preview_single", sku_id=choices[0]["sku_id"], quantity=1)
    elif action == "add" and not ui.get("bundles_stale"):
        options = ui.get("bundles", [])
        selected = next((n for n, b in enumerate(options) if selectable(b, ui)), None)
        if selected is None:
            raise Blocked("no_available_plan")
        args.update(action="add_bundle", bundle_index=selected)
    else:
        raise Blocked("missing_" + action)
    return {"shopping_action": args}


def compact(ui: Row) -> Row:
    """Save synthetic catalogue facts, never session, payment or confirmation identifiers."""
    blocks = ui.get("blocks", [])
    cart: Row = next((b["cart"] for b in blocks if b["type"] == "cart"), {})
    quote: Row = next((b["quote"] for b in blocks if b["type"] == "quote"), {})
    payment: Row = next((b for b in blocks if b["type"] == "payment"), {})
    context = ui.get("shopping_context") or {}
    budget = (context.get("fields") or {}).get("budget") or {}
    return {
        "stage": ui.get("stage"),
        "approval": (ui.get("approval") or {}).get("action"),
        "amount": (ui.get("approval") or {}).get("total_minor"),
        "budget_source": budget.get("source"),
        "budget_minor": context.get("budget_minor"),
        "has_policy_requirement": bool(context.get("policy_requirement")),
        "policy_requirement": (
            scrub(context["policy_requirement"])
            if isinstance(context.get("policy_requirement"), str)
            else None
        ),
        "policy_checks": [
            {
                "sku_id": check["sku_id"],
                "status": check["status"],
                "requirement": scrub(check.get("requirement", "")),
                "has_source": bool(
                    check.get("source_type") and check.get("source_id") and check.get("version_id")
                ),
            }
            for check in ui.get("policy_checks", [])
        ],
        "cart": {i["sku_id"]: i["quantity"] for i in cart.get("lines", [])},
        "cart_total": cart.get("subtotal_minor"),
        "quote_total": quote.get("total_minor"),
        "quote_lines": [
            [line["sku_id"], line["quantity"], line["unit_price_minor"]]
            for line in quote.get("lines", [])
        ],
        "payment_total": payment.get("total_minor"),
        "items": [
            {
                **{
                    k: i.get(k)
                    for k in (
                        "sku_id",
                        "product_id",
                        "name",
                        "unit_price_minor",
                        "attributes",
                        "available_quantity",
                        "requirement_conflicts",
                    )
                },
                "policy_evidence": [
                    {"requirement": scrub(fact["requirement"]), "status": fact["status"]}
                    for fact in i.get("policy_evidence", [])
                ],
            }
            for i in items(ui)
        ],
        "comparison": [i["sku_id"] for i in (ui.get("comparison") or {}).get("items", [])],
        "bundles": [
            {
                "total": b["total_minor"],
                "missing": b.get("missing", []),
                "within": b.get("within_budget"),
                "orderable": (b.get("cart_preview") or {}).get("orderable"),
                "item_facts": [
                    {k: i.get(k) for k in ("sku_id", "name", "attributes")} for i in b["lines"]
                ],
                "lines": [[i["sku_id"], i["quantity"], i["unit_price_minor"]] for i in b["lines"]],
            }
            for b in ui.get("bundles", [])
        ],
    }


def scrub(text: str) -> str:
    text = re.sub(r"(?i)(工单号|ticket)\s*#\d+", r"\1 [demo-id]", text)
    return re.sub(
        r"\b(?:[a-zA-Z]+_)?[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{16,})\b",
        "[demo-id]",
        text,
        flags=re.ASCII,
    )


class Pace:
    """Share the visitor dev budget across workers, including fast UI actions."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.next_start = 0.0

    def defer(self, seconds: float) -> None:
        # A throttle response can arrive while the other worker is asleep.
        self.next_start = max(self.next_start, time.monotonic() + seconds)

    async def wait(self) -> None:
        async with self.lock:
            while (remaining := self.next_start - time.monotonic()) > 0:
                await asyncio.sleep(remaining)
            self.next_start = time.monotonic() + 2.2


async def play(
    client: httpx.AsyncClient,
    case: Journey,
    pace: Pace,
    record: Callable[[Row], None] | None = None,
) -> Row:
    turns: list[Row] = []
    row: Row = {"id": case.id, "category": case.category, "turns": turns}
    receipt: Row = {}
    last_message_id = None
    target = None
    observed: Row = {}
    try:
        session = (await client.post("bootstrap", json={})).raise_for_status().json()["session"]
        scope = {"session_id": session["id"], "expected_session_key": session["session_key"]}
        for index, step in enumerate(case.turns, 1):
            if record:
                record(
                    {
                        "id": case.id,
                        "step": index,
                        "event": "planned",
                        "say": step.say,
                        "action": step.action,
                    }
                )
            if step.action in ("history", "status"):
                if step.action == "status" and not target:
                    raise Blocked("no_purchase")
                path = "history" if step.action == "history" else f"commerce/purchases/{target}"
                state = (await client.get(path, params=scope)).raise_for_status().json()
                if (
                    state["session_id"] != scope["session_id"]
                    or state["session_key"] != scope["expected_session_key"]
                ):
                    raise Interrupted("readback_scope")
                if step.action == "history":
                    messages = state["messages"]
                    if not last_message_id or not any(
                        m.get("message_id") == last_message_id and m["status"] == "completed"
                        for m in messages
                    ):
                        raise Blocked("reply_not_persisted")
                    turns.append(
                        {"read": "history", "answer": "history", "messages": len(messages)}
                    )
                else:
                    if state["ui"]["purchase_id"] != target:
                        raise Blocked("wrong_purchase")
                    receipt = {"ui": state["ui"]}
                    turns.append({"read": "status", "answer": "status", **compact(state["ui"])})
                if record:
                    record({"id": case.id, "step": index, "event": "read", "response": turns[-1]})
                continue
            action = controls(step, receipt, target)
            await pace.wait()
            if record:
                record(
                    {
                        "id": case.id,
                        "step": index,
                        "event": "sent",
                        "say": step.say,
                        "action": step.action,
                    }
                )
            start = time.monotonic()
            observed = {}
            chunks: list[str] = []
            try:
                async with client.stream(
                    "POST",
                    "chat/stream",
                    json={
                        **scope,
                        "message": step.say,
                        "include_citations": True,
                        "include_completion": True,
                        **action,
                    },
                ) as response:
                    response.raise_for_status()
                    async for chunk in response.aiter_text():
                        chunks.append(chunk)
            except httpx.HTTPError:
                if chunks:
                    # Preserve complete SSE frames received before a disconnect.
                    # No receipt is trusted on a failed transport.
                    prefix = "".join(chunks).replace("\r\n", "\n").rpartition("\n\n")[0]
                    if prefix:
                        with suppress(Interrupted, ValueError, KeyError, TypeError, AttributeError):
                            decode(prefix, scope, observed=observed)
                raise
            answer, receipt, citations, trace = decode("".join(chunks), scope, observed=observed)
            last_message_id = receipt["message_id"]
            ui = receipt.get("ui") or {}
            if ui:
                if ui.get("mode") != "mock":
                    raise Blocked("not_simulated")
                if action and target != ui["purchase_id"]:
                    raise Blocked("purchase_changed")
                target = ui["purchase_id"]
            turns.append(
                {
                    "answer": scrub(answer),
                    "citations": citations,
                    "trace": trace,
                    "seconds": round(time.monotonic() - start, 2),
                    "orders": len(receipt.get("recent_orders", [])),
                    **compact(ui),
                }
            )
            if step.action == "add":
                turns[-1]["plan"] = action["shopping_action"]["bundle_index"]
            if step.action == "compare":
                turns[-1]["selected"] = action["shopping_action"]["sku_ids"]
            if step.action == "preview":
                selected = action["shopping_action"]
                turns[-1]["preview_selection"] = [selected["sku_id"], selected["quantity"]]
            if record:
                record({"id": case.id, "step": index, "event": "reply", "response": turns[-1]})
            observed = {}
    except Blocked as exc:
        row["blocked"] = str(exc)
    except Interrupted as exc:
        row["error"] = str(exc)
    except httpx.HTTPStatusError as exc:
        row["error"] = f"http_{exc.response.status_code}"
        if exc.response.status_code == 429:
            retry_after = exc.response.headers.get("retry-after", "")
            pace.defer(
                max(5, int(retry_after))
                if retry_after.isascii() and retry_after.isdecimal() and len(retry_after) < 6
                else 60
            )
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        row["error"] = type(exc).__name__
    if observed and ("error" in row or "blocked" in row):
        row["partial_response"] = {
            "answer": observed.get("answer", ""),
            "trace": {
                key: value
                for key, value in observed.get("trace", {}).items()
                if isinstance(value, str) and re.fullmatch(r"[A-Za-z_]{1,64}", value)
            },
            "confirmed": False,
        }
    if record and ("error" in row or "blocked" in row):
        record(
            {
                "id": case.id,
                "step": len(turns) + 1,
                "event": "stopped",
                "reason": row.get("error") or row.get("blocked"),
                **(
                    {"partial_response": row["partial_response"]}
                    if "partial_response" in row
                    else {}
                ),
            }
        )
    return row
