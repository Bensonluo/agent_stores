"""Exercise the compact path against real local catalog and conversation state."""

from unittest.mock import AsyncMock

import httpx
import pytest

from app.config.settings import settings
from app.services.commerce.catalog_lookup import simple_read
from app.services.llm.base import LLMMessage, prefer_short_inference
from app.services.llm.glm_client import GLMClient
from app.tests.e2e.category_eval import CASES, OFFERS
from app.tests.e2e.compare_shopping_speed import timing
from app.tests.e2e.shopping_eval import collect_turn, store
from app.tests.evaluation.test_guest_commerce_flow import _chat

TASK = CASES[0][1]
MATCH = {
    "query": "机械键盘",
    "attributes": {"颜色": ["白色"], "配列": ["87键"], "轴体": ["红轴"]},
    "max_price": 220,
    "show_cards": True,
}


@pytest.mark.parametrize(
    "message",
    [
        "价格在220元以内的机械键盘，帮我加购",
        "机械键盘价格不超过220元，直接下单",
        "库存有变化，帮我退款",
        "记住我的预算是220元",
        "比较下哪款键盘性价比高，预算220元",
        "有现货吗，支持七天退货吗",
        "适合写代码的键盘，预算220元",
        "看看键盘",
    ],
)
def test_complex_or_ambiguous_request_keeps_normal_planner(message):
    assert not simple_read(message)


@pytest.mark.parametrize(
    "overrides,enabled,steps",
    [({}, True, 1), ({"show_cards": False}, True, 2), ({"max_price": 1}, True, 2), ({}, False, 2)],
)
async def test_only_verified_cards_can_finish_the_turn(
    tmp_path, monkeypatch, overrides, enabled, steps
):
    monkeypatch.setattr(settings, "COMMERCE_COMPACT_LOOKUP", enabled)
    plan = {"tool": "search_products", "arguments": {**MATCH, **overrides}}
    async with store(False, tmp_path, OFFERS) as shop:
        items, trace, changed, _, error, ok = await collect_turn(shop, TASK, plan, False, {})
        assert ok and not error and not changed
        assert len(shop.llm.tool_messages) == steps
        assert [t["name"] for t in trace] == ["commerce_search_products"]
        if steps == 1:
            assert [i["sku_id"] for i in items] == [OFFERS[4][0]]


async def test_split_budget_then_search_preserves_tool_result(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "COMMERCE_COMPACT_LOOKUP", True)
    change = {"key": "budget", "source": "explicit", "value": "220元", "evidence": "220元"}
    async with store(False, tmp_path, OFFERS) as shop:
        shop.llm.plans = [
            {
                "tool": "update_shopping_context",
                "arguments": {"changes": [change], "budget_yuan": 220},
            },
            {"tool": "search_products", "arguments": MATCH},
            None,
        ]
        response = await _chat(shop.client, shop.browser, TASK)
        assert response.is_success
        assert "云程" in response.text
        assert len(shop.llm.tool_messages) == 2
        followup = shop.llm.tool_messages[1]
        assert [m.role for m in followup[-3:]] == ["user", "assistant", "tool"]
        assert "context is now updated" in followup[0].content


@pytest.mark.parametrize("unexpected", [None, {"tool": "edit_cart", "arguments": {}}])
async def test_missing_or_out_of_scope_call_restarts_with_full_context(
    tmp_path, monkeypatch, unexpected
):
    monkeypatch.setattr(settings, "COMMERCE_COMPACT_LOOKUP", True)
    async with store(False, tmp_path, OFFERS) as shop:
        _, trace, changed, _, error, _ = await collect_turn(shop, TASK, unexpected, False, {})
        assert not error and not changed and not trace
        first, retried = shop.llm.tool_messages
        assert "read-only lookup" in first[0].content
        assert "read-only lookup" not in retried[0].content
        assert retried[-1].content == first[-1].content


@pytest.mark.parametrize("model", ["glm-5.3-flash", "glm-4"])
async def test_short_inference_is_scoped_to_supported_calls(model, monkeypatch):
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "http://local.test"),
        json={
            "model": model,
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        },
    )
    async with GLMClient(api_key="local-test", model=model) as llm:
        post = AsyncMock(return_value=response)
        monkeypatch.setattr(llm.client, "post", post)
        monkeypatch.setattr(llm, "_auth_headers", lambda: {})
        messages = [LLMMessage(role="user", content="hello")]
        with pytest.raises(RuntimeError), prefer_short_inference():
            await llm.generate(messages)
            raise RuntimeError
        await llm.generate(messages)
        first, second = [c.kwargs["json"] for c in post.await_args_list]
        assert first.get("thinking") == (
            {"type": "disabled"} if model.startswith("glm-5") else None
        )
        assert "thinking" not in second


def test_timings_exclude_button_only_turns_from_model_percentiles():
    events = [
        {"phase": "chat", "ms": 100, "turn": 1},
        {
            "phase": "route",
            "ms": 75,
            "turn": 1,
            "model": "m",
            "prompt_tokens": 3,
            "completion_tokens": 1,
        },
        {"phase": "store", "ms": 15, "turn": 1},
        {"phase": "chat", "ms": 5, "turn": 2},
    ]
    result = timing(events)
    assert result["median_ms"] == 100 and result["total_ms"] == 105
    assert result["stage_ms"]["other"] == 15
    with pytest.raises(ValueError, match="Duplicate"):
        timing([*events, events[0]])
    events[1].pop("completion_tokens")
    with pytest.raises(ValueError, match="unreported"):
        timing(events)
