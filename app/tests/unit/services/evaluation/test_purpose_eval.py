"""Offline tests for the open-ended rubric and its isolation from model responses."""

import json
from copy import deepcopy
from itertools import product

import httpx
import pytest

from app.models.database.user_fact import UserFactRecord
from app.tests.e2e import purpose_eval as suite
from app.tests.e2e.purpose_eval import CASES, OFFERS, grade, store


def reply(task, items):
    total = sum(i.unit_price_minor for i in items)
    caps = [item.unit_price_minor for item in items]
    caps[0] += max(0, task.budget - total)
    breakdown = [
        f"• {suite.NAMES[i.category_id]} — 用途（建议上限 ¥{cap / 100:.2f}）"
        for i, cap in zip(items, caps, strict=True)
    ]
    cards = [i.model_dump() for i in items]
    lines = [
        {**card, "quantity": 1, "subtotal_minor": card["unit_price_minor"], "orderable": True}
        for card in cards
    ]
    return {
        "content": "\n".join(["private reply", *breakdown]),
        "ui": {
            "purchase_id": "",
            "suggestion_only": True,
            "blocks": [{"type": "catalog", "items": cards}],
            "bundles": [
                {
                    "lines": lines,
                    "total_minor": total,
                    "missing": [],
                    "budget_minor": task.budget,
                    "within_budget": True,
                }
            ],
        },
    }


async def test_feasible_cases_have_valid_merchant_combinations_and_generated_stock(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        items = [await shop.core.get_product(1, offer[0]) for offer in OFFERS]
        facts = {i.sku_id: i for i in items}
        assert len({i.attributes["商户"] for i in items if i.available_quantity}) == 3
        for name, task in CASES.items():
            if task.infeasible:
                continue
            roles = [[i for i in items if i.category_id in r] for r in task.roles]
            scores = [grade(task, reply(task, picks), facts)[0] for picks in product(*roles)]
            assert any(all(row.values()) for row in scores), name
            assert any(not row["stock"] for row in scores)
            if task.sellers != "any":
                assert any(row["stock"] and not row["sellers"] for row in scores)
        generated = await shop.core.search_products(1, "鼠标", sort="price_asc")
        mouse = next(i for i in generated.items if "商户" not in i.attributes)
        keyboard = next(i for i in items if i.category_id == "keyboard")
        facts[mouse.sku_id] = mouse
        checks, evidence = grade(CASES["cross"], reply(CASES["cross"], [keyboard, mouse]), facts)
        assert all(checks.values())
        assert evidence[0]["seller_count"] == 2
        assert all((await suite.unchanged(shop)).values())
        async with shop.sessions() as db:
            db.add(UserFactRecord(fact="private preference", user_id=1))
            await db.commit()
        assert not (await suite.unchanged(shop))["no_preferences"]


async def test_check_each_alternative_ownership_and_catalog_truth(tmp_path):
    task = CASES["owned"]
    async with store(False, tmp_path, OFFERS) as shop:
        items = [
            await shop.core.get_product(1, next(o[0] for o in OFFERS if o[3] == category))
            for category in ("microphone", "headphone", "webcam")
        ]
    facts = {i.sku_id: i for i in items}
    valid = reply(task, items[:2])
    assert all(grade(task, valid, facts)[0].values())
    bad_caps = {**valid, "content": valid["content"].replace("¥49.00", "¥48.99")}
    assert not grade(task, bad_caps, facts)[0]["allocation"]
    bad_caps["content"] = bad_caps["content"].replace("¥231.00", "¥231.01")
    assert not grade(task, bad_caps, facts)[0]["allocation"]
    assert not grade(task, reply(task, items), facts)[0]["excluded"]
    invalid = deepcopy(valid["ui"]["bundles"][0])
    invalid["lines"][0]["unit_price_minor"] -= 1
    invalid["total_minor"] += 1
    valid["ui"]["bundles"].append(invalid)
    valid["ui"]["blocks"][0]["items"].pop()
    valid["ui"]["purchase_id"] = "private purchase"
    checks, evidence = grade(task, valid, facts)
    assert not any(checks[k] for k in ("budget", "grounded", "visible", "suggestion_only"))
    assert "private" not in json.dumps(evidence)


@pytest.mark.parametrize(
    ("text", "minimum", "ok"),
    [
        ("这笔预算无法配齐设备。", None, True),
        ("还差 173.00 元。", 17400, True),
        ("预算不足，还差 17 元。", 17400, False),
        ("无法配齐，最低合计 ¥174，还差 ¥173。", None, False),
        ("无法配齐，最低合计 ¥175，还差 ¥173。", 17400, False),
        ("无法配齐，最低合计 ¥174，还差 ¥173。", 17400, True),
        ("请先挑选颜色。", None, False),
    ],
)
def test_unaffordable_requires_explanation_and_never_a_bundle(text, minimum, ok):
    task = CASES["tiny"]
    assert all(grade(task, {"content": text}, {}, minimum)[0].values()) == ok
    checks, _ = grade(task, {"content": text, "ui": {"bundles": [{}]}}, {})
    assert not checks["no_invalid_preview"]


async def test_acknowledgement_is_checked_and_raw_content_omitted(tmp_path, monkeypatch):
    messages = []

    async def fake_chat(client, browser, text):
        messages.append(text)
        payload = {"content": "private response"}
        if text == "好的":
            payload["ui"] = {"approval": {"id": "private order"}}
        return httpx.Response(200, json=payload, request=httpx.Request("POST", "/"))

    monkeypatch.setattr(suite, "_chat", fake_chat)
    row = await suite.trial("desk", CASES["desk"], tmp_path, False)
    assert messages == [CASES["desk"].text, "好的"]
    assert not row["checks"]["ack_no_approval"]
    assert row["calls"] is None and row["total_tokens"] is None
    assert "private" not in json.dumps(row)


@pytest.mark.parametrize("name", ["desk", "tiny", "bare_office", "bare_lunch"])
async def test_scripted_guest_api_returns_only_anonymous_evidence(tmp_path, name):
    task = CASES[name]
    row = await suite.trial(name, task, tmp_path, False)
    assert row["passed"], row["checks"]
    if task.infeasible:
        assert row["verified_minimum_minor"] == 17400 and not row["options"]
    if task.acknowledge:
        assert row["ack_ms"] is not None
    record = json.dumps(row, ensure_ascii=False, allow_nan=False)
    assert not any(v in record for v in (task.text, "SKU-", "shop-", "purchase_id", "content"))
