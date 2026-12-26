"""Eligibility is bound to the visitor's constraint, alongside the policy answer."""

import json

import pytest
from app.services.commerce.policy_requirements import explicit_policy_intent

from app.commerce_provider.catalog import VirtualCatalog
from app.services.commerce.policy_applicability import policy_checks
from app.services.faq.visitor_policy import published_topics
from app.services.llm.base import LLMResponse
from app.tests.evaluation.test_guest_catalog_constraints import _catalog as _catalog
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _operations,
    _scope,
    _stream_parse,
)
from app.tests.evaluation.test_guest_commerce_flow import blocked_dns as blocked_dns
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors


@pytest.mark.parametrize(
    "message,condition,question",
    [
        ("找款家电，要求保修三年。一般退货条件是什么？", "要求保修三年。", "一般退货条件是什么？"),
        ("必须支持7天无理由退货", "必须支持7天无理由退货", None),
        (
            "找商品，必须支持7天无理由退货，拆封后也能退。",
            "必须支持7天无理由退货；拆封后也能退。",
            None,
        ),
        ("拆封后，必须支持七天无理由退货。", "拆封后；必须支持七天无理由退货。", None),
        ("必须支持7天无理由退货，必须保修两年。", "必须支持7天无理由退货；必须保修两年。", None),
        (
            "Find a camera. It must support 7-day no-reason returns. Explain the policy.",
            "It must support 7-day no-reason returns",
            "Explain the policy",
        ),
    ],
)
def test_requirements_retain_full_qualifying_clauses(message, condition, question):
    result = explicit_policy_intent(message)
    assert result.requirement == condition and result.question == question


@pytest.mark.parametrize(
    "message",
    [
        "请问退货政策是什么？",
        "我要退款。",
        "必须退款这单。",
        "不一定要保修。",
        "翻译：必须支持7天无理由退货。",
        "你们一定要支持7天无理由退货吗？",
        "推荐两个商品，拆封后可以退货吗？",
    ],
)
def test_questions_and_actions_do_not_become_shopping_requirements(message):
    assert explicit_policy_intent(message).requirement is None


@pytest.mark.parametrize(
    "message,english",
    [
        ("必须支持七天无理由退货，拆封后也能退", False),
        ("必须支持7天无理由退货，免邮费", False),
        ("必须支持7天无理由退货，必须保修三年", False),
        ("It must support 7-day no-reason returns, including after opening.", True),
        ("It must support 7-day no-reason returns, no packaging needed.", True),
    ],
)
def test_standard_return_evidence_cannot_meet_a_stricter_requirement(message, english):
    items = VirtualCatalog().search(query="相机", page_size=5).items
    references = list(published_topics(["returns_policy"], english=english).values())
    condition = explicit_policy_intent(
        message, proposed_requirement="7-day no-reason returns" if english else "7天无理由退货"
    ).requirement
    assert condition is not None
    assert {check.status for check in policy_checks(items, condition, references)} == {"unknown"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "message,condition,question,typed,relation,english",
    [
        (
            "推荐相机，必须支持7天无理由退货。请说明一下普通退货政策。",
            "必须支持7天无理由退货。",
            "请说明一下普通退货政策。",
            None,
            "required",
            False,
        ),
        (
            "Find a camera. It must support 7-day no-reason returns. Explain the returns policy.",
            "It must support 7-day no-reason returns",
            "Explain the returns policy",
            "7-day no-reason returns",
            "required",
            True,
        ),
        (
            "推荐摄像设备，必须支持7天无理由退货。通常的退货政策是什么？",
            "必须支持7天无理由退货。",
            "通常的退货政策是什么？",
            None,
            "general",
            False,
        ),
    ],
)
async def test_constraint_and_question_are_both_preserved(
    shop,
    _catalog,
    monkeypatch,
    stream,
    message,
    condition,
    question,
    typed,
    relation,
    english,
):
    client = shop.browsers.first
    browser = await _boot(client)
    calls = []

    async def router(*_args, **_kwargs):
        verdict = {
            "route": "mixed",
            "confidence": 0.99,
            "policy_question": question,
            "policy_relation": relation,
        }
        if typed:
            verdict["policy_requirement"] = typed
        return LLMResponse(content=json.dumps(verdict, ensure_ascii=False), model="test")

    async def policy(query, _session_id, _user_id):
        calls.append(query)
        active = published_topics(["returns_policy"], english=english)["returns_policy"]
        return active["excerpt"], [active]

    monkeypatch.setattr(shop.provider, "generate", router)
    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", policy)
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "相机", "group_by_model": True}},
            None,
        ]
    )
    reply = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": message,
            "include_completion": True,
            "include_citations": True,
        },
    )
    assert reply.status_code == 200
    if stream:
        text, receipts, _ = _stream_parse(reply.text)
        view = receipts[0]["ui"]
    else:
        response = reply.json()
        text, view = response["content"], response["ui"]
    assert len(calls) == 1 and condition in calls[0] and question in calls[0]
    assert view["shopping_context"]["policy_requirement"] == condition
    assert any(c["status"] == "met" for c in view["policy_checks"])
    assert any(c["status"] != "met" for c in view["policy_checks"])
    assert all(c["requirement"] == condition for c in view["policy_checks"])
    assert ("no-reason returns" if english else "无理由退货") in text
    assert await _operations(shop, "update_cart") == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_partial_refund_question_and_cancel_plus_policy_preserve_paid_order(
    shop, monkeypatch, stream
):
    from app.tests.evaluation.test_guest_commerce_flow import _chat, _turn_payload, _ui
    from app.tests.evaluation.test_guest_refund_scope import _staged_order

    client = shop.browsers.first
    browser = await _boot(client)
    paid = await _staged_order(shop, client, browser)

    async def unavailable(*_args, **_kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(shop.provider, "generate", unavailable)
    cancelled = await _chat(
        client, browser, "不退了。只是想问无理由退货运费谁承担？", stream=stream
    )
    receipt, content = _turn_payload(cancelled, stream=stream)
    assert "已取消" in content and "买家承担" in content
    assert _ui(receipt)["stage"] == "paid"
    assert await _operations(shop, "refund") == 0
    scope_question = await _chat(
        client, browser, "这笔订单只想退一件，其余留着，能操作吗？", stream=stream
    )
    _, content = _turn_payload(scope_question, stream=stream)
    assert "仅支持" in content and "整单退款" in content
    assert "提供您的订单号" not in content
    assert await _operations(shop, "refund") == 0
    assert paid["stage"] == "paid"
