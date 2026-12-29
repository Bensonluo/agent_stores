"""Select GLM guest thresholds on fixed calibration data, never on the probe set.

Replay real similarities through the same guards as a visitor viewing a
keyboard catalog. Include rejected cases in the report, not in threshold fitting.
"""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config.settings import settings
from app.services.commerce.guidance import TurnCatalog
from app.services.intent.exemplar_store import ExemplarMatch, _cosine
from app.services.intent.guest_funnel import GuestIntentFunnel, guest_entries
from app.services.intent.guest_glm import GuestEmbeddings
from app.tests.e2e.dialogue_eval import OFFERS
from app.tests.e2e.guest_calibration import CALIBRATION
from app.tests.e2e.shopping_eval import store


class Replay:
    async def match_label(self, query):
        return self.hit


async def scores():
    samples = [(e.label, t) for e in guest_entries() for t in e.texts]
    texts = [t for _, t in samples]
    queries = [text for _, text, _ in CALIBRATION]
    if set(texts).intersection(queries):
        raise ValueError("Calibration examples overlap the index")
    if not settings.GLM_API_KEY:
        raise ValueError("Calibration requires GLM_API_KEY")
    client = GuestEmbeddings(settings.GLM_API_KEY)
    try:
        index = (await client.embed(texts)).embeddings
        vectors = (await client.embed(queries)).embeddings
    finally:
        await client.close()
    if not all(len(v) == client.dimensions for v in index + vectors):
        raise ValueError("Inconsistent embedding dimensions")
    rows = []
    replay = Replay()
    funnel = GuestIntentFunnel(replay)
    with TemporaryDirectory() as root:
        async with store(False, Path(root), OFFERS) as shop:
            catalog = TurnCatalog(shop.purchases, 1)
            catalog.previous_category = "keyboard"
            full = await catalog.read()
            assert any(c.category_id == "keyboard" for c in full.categories)
            for (key, text, expected), vec in zip(CALIBRATION, vectors, strict=True):
                best = {}
                for (label, _), example in zip(samples, index, strict=True):
                    best[label] = max(best.get(label, -1), _cosine(vec, example))
                first, second = sorted(best, key=best.get, reverse=True)[:2]
                replay.hit = ExemplarMatch(first, best[first], {})
                decision = await funnel.select(text, None, catalog)
                lane = decision.route if decision else "defer"
                layer = decision.layer if decision else None
                rows.append(
                    {
                        "case": key,
                        "expected": expected,
                        "lane": lane,
                        "layer": layer,
                        "score": best[first],
                        "gap": best[first] - best[second],
                    }
                )
    return rows


def measure(rows, threshold, margin):
    accepted = [
        r
        for r in rows
        if r["layer"] == "vector_recall" and r["score"] >= threshold and r["gap"] >= margin
    ]
    errors = sum(r["lane"] != r["expected"] for r in accepted)
    return {
        "threshold": threshold,
        "margin": margin,
        "hits": len(accepted) - errors,
        "errors": errors,
    }


def choose(rows):
    # Fixed search space. Require no false shortcuts, then maximize coverage.
    # Prefer higher score and larger gap for the same coverage.
    options = [
        measure(rows, score / 100, gap / 100) for score in range(66, 95, 2) for gap in range(3, 13)
    ]
    safe = [r for r in options if not r["errors"] and r["hits"]]
    if not safe:
        raise ValueError("No useful setting passed the precision gate")
    return max(safe, key=lambda r: (r["hits"], r["threshold"], r["margin"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    data = asyncio.run(scores())
    report = {"baseline": measure(data, 0.82, 0.06), "chosen": choose(data), "rows": data}
    args.output.write_text(json.dumps(report, indent=2))
    print(report["baseline"], report["chosen"])
