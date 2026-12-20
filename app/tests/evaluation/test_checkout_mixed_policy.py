"""A mixed request may prepare a quote while answering policy, without ordering."""

import json

import pytest

from app.services.commerce.conversation import mixed_checkout_step
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _chat,
    _counts,
    _quoted,
    _scope,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize(
    ("message", "question"),
    [
        (
            "请先结算当前购物车，只看报价不要下单；另外质量问题退货运费谁承担？",
            "质量问题退货运费谁承担？",
        ),
        ("质量问题退货运费谁承担？顺便结算当前购物车，只看报价", "质量问题退货运费谁承担？"),
        (
            "Who pays return shipping? Also checkout my cart, quote only.",
            "Who pays return shipping?",
        ),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
async def test_checkout_plus_policy_quotes_without_order(
    shop, monkeypatch, stream, message, question
):
    client = shop.browsers.first
    browser = await _boot(client)
    await _quoted(shop, client, browser)
    deferred = await _chat(client, browser, "暂不下单", shop=shop)
    assert _ui(deferred.json())["stage"] == "cart"

    async def router(*args, **kwargs):
        return LLMResponse(
            content=json.dumps({"route": "mixed", "confidence": 0.99, "policy_question": question}),
            model="test",
        )

    async def policy(*args, **kwargs):
        return "质量问题运费由平台承担。", []

    monkeypatch.setattr(shop.provider, "generate", router)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={**_scope(browser), "message": message, "include_completion": True},
    )
    payload, answer = _turn_payload(response, stream=stream)
    assert _ui(payload)["stage"] == "quoted"
    assert "质量问题运费由平台承担" in answer
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize(
    "message",
    [
        "不要结算购物车，退货运费谁承担？",
        "可以结算当前购物车吗？退货运费谁承担？",
        "先结算，先不要结算；退货运费谁承担？",
        "Do not checkout my cart. Who pays return shipping?",
        "Can I checkout my cart? Who pays return shipping?",
    ],
)
def test_mixed_checkout_does_not_turn_negation_or_question_into_action(message):
    assert mixed_checkout_step(message, "cart", "退货运费谁承担？") is None
    assert mixed_checkout_step("结算，退货运费谁承担？", "quoted", "退货运费谁承担？") is None
