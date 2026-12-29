"""Open-ended shopping suggestions keep the decision with the visitor."""

import json
from random import Random

import pytest

from app.commerce_provider.catalog import VirtualCatalog
from app.services.commerce.catalog_constraints import setup_requirements
from app.services.commerce.purpose_advice import allocate, budget
from app.services.llm.base import LLMResponse
from app.tests.e2e.purpose_eval import CASES, OFFERS, script, store, unchanged
from app.tests.evaluation.test_guest_commerce_flow import _chat, _turn_payload


def plan(*categories):
    return {
        "tool": "suggest_setup",
        "arguments": {
            "lines": [
                {"category_id": name, "share": i + 1, "reason": "可按用途取舍"}
                for i, name in enumerate(categories)
            ]
        },
    }


@pytest.mark.parametrize(
    "text,value",
    [
        ("居家办公，预算2000元", 200000),
        ("出差，两千元", 200000),
        ("带饭，预算只有79.99元", 7999),
        ("home office, budget of 1,260.50 yuan", 126050),
        ("总预算 1.5万", 1500000),
        ("2K显示器，预算 ¥500", 50000),
        ("预算300元或预算400元", None),
        ("预算为0元", None),
        ("想要2K显示器", None),
        ("预算2.999元", None),
        ("预算2千元", 200000),
    ],
)
def test_amounts(text, value):
    assert budget(text) == value


def test_reserve_necessary_prices_then_balance_soft_shares_in_cents():
    assert allocate(10001, [9000, 100], [40, 60]) == [9000, 1001]
    assert allocate(10001, [5, 5], [50, 50]) == [5001, 5000]
    rng = Random(91)
    for _ in range(200):
        costs = [rng.randint(1, 20000) for _ in range(rng.randint(2, 4))]
        weights = [rng.randint(1, 100) for _ in costs]
        amount = sum(costs) + rng.randint(0, 40000)
        caps = allocate(amount, costs, weights)
        assert sum(caps) == amount and all(a >= b for a, b in zip(caps, costs, strict=True))
    with pytest.raises(ValueError):
        allocate(5, [3, 3], [1, 1])


@pytest.mark.parametrize("stream", [False, True])
async def test_advice_followups_do_not_grant_authority(tmp_path, stream):
    async with store(False, tmp_path, OFFERS) as shop:
        shop.llm.plans = [
            script(CASES["desk"]),
            {"tool": "update_cart_lines", "arguments": {"lines": []}},
        ]
        reply = await _chat(shop.client, shop.browser, CASES["desk"].text, stream=stream)
        payload, text = _turn_payload(reply, stream=stream)
        assert payload["ui"]["suggestion_only"] and not payload["ui"]["purchase_id"]
        assert "上限" in text and len(payload["ui"]["bundles"]) == 2
        assert not payload["ui"]["bundles"][0].get("cart_preview")
        for follow in [
            "好的",
            "就这样",
            "我选方案一",
            "就按这个",
            "帮我决定",
            "谢谢",
            "确认",
            "把方案一加购",
            "不用了",
        ]:
            answer = await _chat(shop.client, shop.browser, follow, stream=stream)
            data, _ = _turn_payload(answer, stream=stream)
            assert data["ui"]["suggestion_only"] and not data["ui"].get("approval")
            assert all((await unchanged(shop)).values())
        assert len(shop.llm.plans) == 1


async def test_revisions_preserve_budget_avoid_ownership_and_can_switch_tasks(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        shop.llm.plans = [
            script(CASES["desk"]),
            plan("keyboard", "monitor"),
            plan("keyboard", "monitor"),
            script(CASES["lunch"]),
        ]
        for text, amount, expected in [
            (CASES["desk"].text, 30000, {"mouse", "keyboard"}),
            ("我有鼠标了，不需要鼠标，换一个搭配。", 30000, {"keyboard", "monitor"}),
            ("预算改成270元。", 27000, {"keyboard", "monitor"}),
            (CASES["lunch"].text, 8000, {"food_containers", "tableware"}),
        ]:
            reply = await _chat(shop.client, shop.browser, text)
            ui = reply.json()["ui"]
            assert ui["suggestion_only"] and ui["bundles"][0]["budget_minor"] == amount
            assert {item["category_id"] for b in ui["blocks"] for item in b["items"]} == expected
        assert all((await unchanged(shop)).values())


@pytest.mark.parametrize(
    "invalid",
    ["extra_write", "unknown_category", "bad_share", "missing_role", "excluded", "duplicate"],
)
async def test_bad_tool_call_is_not_a_fallback_to_purchase(tmp_path, monkeypatch, invalid):
    async with store(False, tmp_path, OFFERS) as shop:
        args = script(CASES["owned"])["arguments"]
        lines = args["lines"]
        if invalid == "unknown_category":
            lines[0]["category_id"] = "missing"
        if invalid == "bad_share":
            lines[0]["share"] = True
        if invalid == "missing_role":
            lines.pop()
        if invalid == "excluded":
            lines[0]["category_id"] = "webcam"
        if invalid == "duplicate":
            lines[0]["category_id"] = lines[1]["category_id"]

        async def choose(messages, tools):
            assert [t["function"]["name"] for t in tools] == ["commerce_suggest_setup"]
            calls = [{"id": "a", "name": "commerce_suggest_setup", "arguments": json.dumps(args)}]
            if invalid == "extra_write":
                calls.append({"id": "b", "name": "commerce_prepare_checkout", "arguments": "{}"})
            return LLMResponse(content="已经帮你买了", tool_calls=calls, model="test")

        monkeypatch.setattr(shop.llm, "generate_with_tools", choose)
        reply = await _chat(shop.client, shop.browser, CASES["owned"].text)
        assert reply.status_code == 200
        data = reply.json()
        assert data["ui"]["suggestion_only"] and not data["ui"].get("bundles")
        assert "已经帮你买了" not in data["content"]
        assert all((await unchanged(shop)).values())


async def test_at_most_one_verified_substitution(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        shop.llm.plans = [plan("tv", "speaker"), plan("projector", "speaker")]
        reply = await _chat(shop.client, shop.browser, CASES["cinema"].text)
        data = reply.json()
        assert data["ui"]["bundles"][0]["total_minor"] == 69500
        assert len(shop.llm.tool_messages) == 2
        assert all((await unchanged(shop)).values())


async def test_use_reasons_cannot_claim_payment_or_price(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        proposed = script(CASES["desk"])
        proposed["arguments"]["lines"][0]["reason"] = "已支付999元"
        shop.llm.plans = [proposed]
        reply = await _chat(shop.client, shop.browser, CASES["desk"].text)
        assert "已支付999元" not in reply.json()["content"]
        assert all((await unchanged(shop)).values())


async def test_advice_matches_advertised_types_and_checks_assumptions(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        proposed = plan("food_containers", "tableware")
        proposed["arguments"]["assumption"] = "办公室已有基本加热设备"
        proposed["arguments"]["lines"][0]["subtype"] = "便当盒"
        proposed["arguments"]["lines"][1]["subtype"] = "筷勺"
        shop.llm.plans = [proposed]
        reply = await _chat(shop.client, shop.browser, CASES["lunch"].text)
        data = reply.json()
        assert "办公室已有基本加热设备" in data["content"]
        assert {
            line["attributes"]["类型"] for b in data["ui"]["bundles"] for line in b["lines"]
        } == {"便当盒", "筷勺"}
        assert all((await unchanged(shop)).values())


async def test_advice_revisions_keep_constraints_beyond_recent_three(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        base = plan("keyboard", "mouse")
        shop.llm.plans = [base] * 6 + [plan("keyboard", "monitor")]
        for text in [
            CASES["desk"].text,
            "我已有显示器，必须同一家店。",
            "预算改为400元。",
            "预算改为350元。",
            "预算改为320元。",
            "预算改为310元。",
        ]:
            reply = await _chat(shop.client, shop.browser, text)
            opts = reply.json()["ui"]["bundles"]
            assert opts
            if text != CASES["desk"].text:
                assert all(len({i["attributes"]["商户"] for i in o["lines"]}) == 1 for o in opts)
        reply = await _chat(shop.client, shop.browser, "预算改为300元。")
        assert reply.json()["ui"]["suggestion_only"] and not reply.json()["ui"]["bundles"]
        assert all((await unchanged(shop)).values())


async def test_a_store_alternative_does_not_drop_functions(tmp_path):
    async with store(False, tmp_path, OFFERS) as shop:
        shop.llm.plans = [plan("bags", "storage", "luggage")]
        reply = await _chat(shop.client, shop.browser, CASES["trip"].text)
        ui = reply.json()["ui"]
        assert ui["bundles"] and all(len(o["lines"]) == 3 for o in ui["bundles"])
        assert all((await unchanged(shop)).values())


async def test_advice_rechecks_required_specs_before_price_and_keeps_them_on_revision(tmp_path):
    offers = []
    for entry in OFFERS:
        sku, shop_id, name, category, attrs, *rest = entry
        if category == "webcam" and name.endswith(" 1"):
            attrs = json.dumps({**json.loads(attrs), "分辨率": "4K"})
        offers.append((sku, shop_id, name, category, attrs, *rest))
    async with store(False, tmp_path, offers) as shop:
        shop.llm.plans = [plan("webcam", "microphone")] * 4
        for text, resolution in [
            ("视频会议时让同事看清我、听清我，预算175元，帮我配一套。", "1080P"),
            ("画面必须是4K，预算改成200元，麦克风也要。", "4K"),
            ("预算改成175元，其他要求不变。", None),
            ("画面改回1080P，175元以内即可。", "1080P"),
        ]:
            reply = (await _chat(shop.client, shop.browser, text)).json()
            assert reply["ui"]["suggestion_only"]
            bundles = reply["ui"]["bundles"]
            if resolution:
                assert bundles and all(
                    any(line["attributes"].get("分辨率") == resolution for line in b["lines"])
                    for b in bundles
                ), text
            else:
                assert not bundles and "还差 ¥4" in reply["content"]
        assert all((await unchanged(shop)).values())


def test_shared_specs_require_a_target_and_only_explicit_changes_replace_them():
    categories = [
        c for c in VirtualCatalog().taxonomy().categories if c.category_id in {"keyboard", "mouse"}
    ]
    assert setup_requirements(categories, "必须是蓝牙", {}) is None
    required = {"mouse": {"连接": "蓝牙"}}
    assert setup_requirements(categories, "鼠标必须是蓝牙", {}) == required
    assert setup_requirements(categories, "最好是有线，预算改成300元", required) == required
    assert setup_requirements(categories, "鼠标连接不限", required) == {}
    assert setup_requirements(categories, "鼠标改成有线", required) == {"mouse": {"连接": "有线"}}
    assert required == {"mouse": {"连接": "蓝牙"}}
