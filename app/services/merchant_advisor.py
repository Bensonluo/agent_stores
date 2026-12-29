"""Store-local decision support. A model may prioritize evidence, never issue mutations."""

import asyncio
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.llm.base import LLMMessage
from app.services.llm.reasoning_filter import strip_reasoning


class Inquiry(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=180)
    days: Literal[1, 7, 31] = 7
    use_model: bool = False


def topic(text):
    for kind, pattern in (
        ("demand", r"供需|需求|热度|热销|demand|popular"),
        ("stock", r"缺货|补货|库存|replenish|stock"),
        ("checkout", r"付款|结算|弃购|checkout|abandon|pay"),
        ("interest", r"加购|转化|成交|卖不|购物车|convert|cart|sell"),
        ("unseen", r"没有曝光|零曝光|无曝光|lack views|no views"),
        ("reach", r"曝光|浏览|流量|发现|traffic|view|discover"),
        ("sales", r"销售|退款|营收|收入|sales|revenue|refund"),
        ("next", r"建议|经营|下一步|优先|关注|处理|today|focus|first|priority|next"),
    ):
        if re.search(pattern, text, re.I):
            return kind
    return "unknown"


def suggestions(report, kind):
    f = report["funnel"]
    rows = []
    if kind in {"demand", "next", "stock"}:
        for p in report.get("supply", [])[:10]:
            if kind == "demand" or p["available"] <= 5:
                rows.append(
                    {
                        "reason": "demand"
                        if p["available"] > 5
                        else ("low" if p["available"] else "empty"),
                        **p,
                    }
                )
    if kind in {"stock", "next"}:
        for p in report["alerts"][:10]:
            rows.append({"reason": "empty" if p["available"] == 0 else "low", **p})
    for p in f["products"][:10]:
        if not p["visitors"]:
            continue
        if kind in {"interest", "checkout", "next"} and p["reached_cart"] > p["converted"]:
            rows.append({"reason": "checkout", **p})
        elif kind in {"interest", "next"} and p["visitors"] > p["reached_cart"]:
            rows.append({"reason": "interest", **p})
        elif kind == "reach":
            rows.append({"reason": "reach", **p})
    if kind in {"next", "reach", "unseen"}:
        rows.extend({"reason": "unseen", **row} for row in report.get("unseen", [])[:5])
    # Single primary action per SKU. Low stock alone is no demand forecast.
    if kind in {"stock", "next"}:
        rank = {"empty": 0, "checkout": 1, "interest": 2, "unseen": 3, "low": 4}
        rows.sort(key=lambda r: rank.get(r["reason"], 5))
    ordered = {}
    for row in rows:
        ordered.setdefault(row["sku"], row)
    return list(ordered.values())[:10]


async def advise(report, query, model=None):
    kind = topic(query.question)
    rows = suggestions(report, kind)
    source = "rules"
    # No user text, identifiers, product names, prices or exact counts leave this boundary.
    if query.use_model and rows:
        source = "fallback"
        if model is not None:
            facts = [
                {
                    "signal": r["reason"],
                    "sample": "small" if r.get("visitors", r.get("shoppers", 0)) < 10 else "larger",
                    "has_sales": bool(r.get("buyers")),
                }
                for r in rows
            ]
            try:
                async with asyncio.timeout(8):
                    response = await model.generate(
                        [
                            LLMMessage(
                                role="system",
                                content='Prioritize one shop action by zero-based index. Prefer out of stock, then supported checkout gaps, then missing exposure. Do not infer causality from small samples. Output only JSON {"index":0}.',
                            ),
                            LLMMessage(
                                role="user", content=json.dumps({"focus": kind, "options": facts})
                            ),
                        ]
                    )
                index = json.loads(strip_reasoning(response.content))["index"]
                if type(index) is int and 0 <= index < len(rows):
                    rows.insert(0, rows.pop(index))
                    source = "model"
            except Exception:
                pass
    return {
        "topic": kind,
        "source": source,
        "as_of": report["as_of"],
        "days": query.days,
        "summary": {k: report["funnel"][k] for k in ("visitors", "reached_cart", "converted")},
        "sales": {k: report["totals"][k] for k in ("gross", "refunds", "net")},
        "items": rows[:3],
    }
