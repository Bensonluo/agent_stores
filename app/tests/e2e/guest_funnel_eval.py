"""Probe the guest selector in disposable context. Remote providers require --live.

These diagnostic examples include known paraphrases. They are separate from
the shopping benchmark and measure lane selection, not downstream answers.
"""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from sqlalchemy import select

from app.config.settings import settings
from app.models.database.commerce import PurchaseSession
from app.services.chat.coordination import SessionCoordinator
from app.services.chat.persistence import ChatMessagePersister
from app.services.commerce.conversation import CommerceConversation
from app.services.intent.guest_funnel import (
    close_guest_intent_funnel,
    get_guest_intent_funnel,
)
from app.services.intent.guest_glm import GuestGLMRecall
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


def summarize(results):
    expected = [r for r in results if r["expected_layer"] == "vector_recall"]
    hits = [r for r in results if r["layer"] == "vector_recall"]
    return {
        "count": len(results),
        "route_correct": sum(r["route_ok"] for r in results),
        "expected_vector": len(expected),
        "recalled": sum(r["layer"] == "vector_recall" and r["route_ok"] for r in expected),
        "vector_hits": len(hits),
        "vector_correct": sum(r["route_ok"] for r in hits),
        "llm_calls": sum(r["llm_calls"] or 0 for r in results),
        "embedding_calls": sum(r["embedding_calls"] for r in results),
        "median_ms": median(r["ms"] for r in results),
        "mean_ms": round(mean(r["ms"] for r in results), 2),
    }


async def run(root, live, *, baseline=False, holdout=False):
    if (baseline or holdout) and not live:
        raise ValueError("The semantic baseline and holdout require --live")
    cases = PROBES
    if holdout:
        from app.tests.e2e.guest_holdout import HOLDOUT

        cases = HOLDOUT
    with patch.object(settings, "GUEST_INTENT_VECTOR_ENABLED", not baseline):
        funnel = get_guest_intent_funnel(allow_remote=live)
        try:
            return await _probe(root, live, baseline, funnel, cases)
        finally:
            await close_guest_intent_funnel(funnel)


async def _probe(root, live, baseline, funnel, cases):
    embedding_calls = 0

    async def count_request(request):
        nonlocal embedding_calls
        embedding_calls += 1

    model = "off" if baseline else "bge-small-zh-v1.5"
    if funnel and isinstance(funnel.recall, GuestGLMRecall):
        model = funnel.recall.client.model
        funnel.recall.client.client.event_hooks["request"].append(count_request)
    start = perf_counter()
    if not funnel or (not baseline and not await funnel.warmup()):
        raise RuntimeError("Guest vector index unavailable")
    warmup = round((perf_counter() - start) * 1000, 2)
    warmup_calls = embedding_calls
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
        for key, text, route, layer in cases:
            if not live and layer == "semantic":
                # A scripted verdict cannot evaluate the residual model leg.
                continue
            before = shop.llm.calls if live else 0
            prior_embeddings = embedding_calls
            start = perf_counter()
            verdict = await conversation.route(
                owner, text, session_id=shop.browser["session"]["id"]
            )
            found = verdict.layer or ("fallback" if verdict.fallback else "semantic")
            route_ok = verdict.route == route and not verdict.fallback
            layer_ok = found != "vector_recall" if layer == "protected" else found == layer
            results.append(
                {
                    "case": key,
                    "layer": found,
                    "route": verdict.route,
                    "confidence": round(verdict.confidence, 4),
                    "ms": round((perf_counter() - start) * 1000, 2),
                    "expected_route": route,
                    "expected_layer": layer,
                    "llm_calls": shop.llm.calls - before if live else None,
                    "embedding_calls": embedding_calls - prior_embeddings,
                    "route_ok": route_ok,
                    "passed": route_ok and layer_ok,
                }
            )
    return {
        "live": live,
        "embedding": model,
        "warmup_calls": warmup_calls,
        "warmup_ms": warmup,
        "summary": summarize(results),
        "results": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--baseline", action="store_true", help="Keep rules but skip embeddings")
    cli.add_argument("--holdout", action="store_true", help="Run the independent transfer cases")
    args = cli.parse_args()
    with TemporaryDirectory() as root:
        report = asyncio.run(
            run(Path(root), args.live, baseline=args.baseline, holdout=args.holdout)
        )
    args.output.write_text(json.dumps(report, indent=2))
    print(report["summary"])
    if not all(r["route_ok" if args.baseline else "passed"] for r in report["results"]):
        raise SystemExit(1)
