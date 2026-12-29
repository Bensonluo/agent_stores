"""Probe the shared guest selector with real local embeddings and disposable context.

These diagnostic examples include known paraphrases. They are separate from
the shopping benchmark and measure lane selection, not downstream answers.
"""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from sqlalchemy import select

from app.models.database.commerce import PurchaseSession
from app.services.chat.coordination import SessionCoordinator
from app.services.chat.persistence import ChatMessagePersister
from app.services.commerce.conversation import CommerceConversation
from app.services.intent.guest_funnel import get_guest_intent_funnel
from app.tests.e2e.dialogue_eval import OFFERS
from app.tests.e2e.shopping_eval import collect_turn, store

# All probes branch independently from the same keyboard results page.
PROBES = [
    ("greeting", "你好", "support", "rule_based"),
    ("support_paraphrase", "在不在呀", "support", "vector_recall"),
    ("human_paraphrase", "我想和真人聊聊", "support", "vector_recall"),
    ("catalog", "帮我找机械键盘，预算150元，只看价格。", "shopping", "rule_based"),
    ("color_options", "还有哪些别的颜色能选呢", "shopping", "vector_recall"),
    ("price_options", "有比这个便宜的吗", "shopping", "vector_recall"),
    ("lower_price", "有没有再便宜些的", "shopping", "vector_recall"),
    ("mixed", "帮我找150元以内的机械键盘，另外退货运费谁承担？", "mixed", "semantic"),
    ("translation", "把“机械键盘价格不超过150元”翻译成英文。", "support", "rule_based"),
]


async def run(root, live):
    funnel = get_guest_intent_funnel()
    start = perf_counter()
    if not funnel or not await funnel.warmup():
        raise RuntimeError("Local guest vector index unavailable")
    warmup = round((perf_counter() - start) * 1000, 2)
    results = []
    async with store(live, root, OFFERS) as shop:
        items, _, changed, _, error, ok = await collect_turn(
            shop,
            "找云栖机械键盘，预算180元，只看价格。",
            {
                "tool": "search_products",
                "arguments": {"query": "云栖 机械键盘", "show_cards": True},
            },
            live,
            {},
        )
        if changed or error or not ok or not items:
            raise RuntimeError("Could not establish a read-only catalog page")
        async with shop.sessions() as db:
            owner = (await db.scalars(select(PurchaseSession.owner_user_id))).one()
        conversation = CommerceConversation(
            shop.purchases,
            SessionCoordinator(shop.sessions),
            ChatMessagePersister(shop.sessions),
            provider=shop.llm,
            intent_funnel=funnel,
        )
        for key, text, route, layer in PROBES:
            if not live and layer == "semantic":
                # A scripted verdict cannot evaluate the residual model leg.
                continue
            start = perf_counter()
            verdict = await conversation.route(
                owner, text, session_id=shop.browser["session"]["id"]
            )
            found = verdict.layer or ("fallback" if verdict.fallback else "semantic")
            results.append(
                {
                    "case": key,
                    "layer": found,
                    "route": verdict.route,
                    "confidence": round(verdict.confidence, 4),
                    "ms": round((perf_counter() - start) * 1000, 2),
                    "passed": found == layer and verdict.route == route,
                }
            )
    return {"live": live, "embedding": "bge-small-zh-v1.5", "warmup_ms": warmup, "results": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    with TemporaryDirectory() as root:
        report = asyncio.run(run(Path(root), args.live))
    args.output.write_text(json.dumps(report, indent=2))
    if not all(r["passed"] for r in report["results"]):
        raise SystemExit(1)
