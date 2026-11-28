"""Request-scoped detection regressions; no live model or commerce calls."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.exceptions import ExternalServiceError
from app.models.enums.intent import TASK_INTENTS, Intent
from app.services.intent.base import IntentDetection, IntentDetector, IntentResult
from app.services.intent.hybrid import HybridIntentDetector
from app.services.intent.llm_based import LLMIntentDetector
from app.services.intent.multi_intent import (
    WAYS_OF_ASKING,
    classify_speech_act,
    is_blocked_request,
    request_spans,
)
from app.services.intent.rule_based import RuleBasedIntentDetector
from app.services.llm.base import LLMServiceBase
from app.services.slot_filling.slot_types import extract_slots_from_message, find_order_ids


def model(content: str) -> Mock:
    service = Mock(spec=LLMServiceBase)
    service.generate = AsyncMock(return_value=SimpleNamespace(content=content))
    return service


def verdict(
    primary: str = "refund",
    primary_query: str = "Refund order A",
    co: list[object] | None = None,
) -> str:
    return json.dumps(
        {
            "primary": primary,
            "confidence": 0.9,
            "primary_query": primary_query,
            "co_detected": co or [],
        }
    )


def requests(result: IntentDetection, original: str) -> list[tuple[Intent, str]]:
    return [(result.primary.intent, result.primary_query or original)] + [
        (item.intent, item.query) for item in result.co_detected
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("return policy", Intent.POLICY),
        ("how do I refund", Intent.FAQ),
        ("退款多久到账", Intent.FAQ),
        ("退货政策是什么", Intent.POLICY),
    ],
)
async def test_keyword_overlap_is_not_a_second_request(query: str, expected: Intent) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is expected
    assert result.co_detected == []
    assert result.primary_query == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("Refund order A and return my shoes", [Intent.REFUND, Intent.RETURN]),
        ("Refund order A; refund order B", [Intent.REFUND, Intent.REFUND]),
        ("我要退款，另外帮我查物流", [Intent.REFUND, Intent.TRACK_SHIPPING]),
        ("我要退货，顺便问下运费怎么算", [Intent.RETURN, Intent.FAQ]),
        ("退货商品A，退货商品B", [Intent.RETURN, Intent.RETURN]),
    ],
)
async def test_independent_requests_keep_original_subspans(
    query: str, expected: list[Intent]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    found = requests(result, query)
    assert [intent for intent, _ in found] == expected
    assert all(span and span in query for _, span in found)
    assert len({span for _, span in found}) == len(found)
    assert result.primary_query != query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Do not refund order A",
        "Don't return my shoes",
        "不要退款",
        "暂时不要退货",
        "Maybe refund order A later",
        "不用退款订单A了，帮我看下物流",
        "无需退款，只查物流",
        "There is no need to refund order A",
        'He said "refund order A"',
        "Explain the phrase 'return my shoes'",
        "如果可以，明天再退款",
        # A write the customer refuses, behind a bare negator.
        "不退款 ORD1001，原因是损坏",
        "我不打算退货 ORD1001，原因是尺寸不合适",
        "不会再换货了，原因是尺寸不合适",
        "没打算申请退款 ORD1001",
        "A refund is not necessary for order ORD1001",
        "I no longer want a refund for order ORD1001",
        "Neither refund nor return order ORD1001",
        "Refund is unnecessary for order ORD1001",
        "It is not required to refund order ORD1001",
        "Forget the refund for order ORD1001",
        # A skipped write. "Just" splits the clause before it, so the skipped
        # write stands alone and must be refused on its own.
        "Skip the refund for order ORD1001",
        "I would skip the refund for order ORD1001",
        # The negation follows the write instead of preceding it.
        "退款不是我要的",
        "Refund order ORD1001 is not what I want",
        # A write disavowed in favour of a state, of a description, or inside
        # a question.
        "不是退款，是退货状态",
        "你们不是退款，是退货吗",
        "我的意思不是退款，是退货 ORD1001 的问题",
    ],
)
async def test_negated_deferred_and_quoted_requests_are_not_executable(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent not in {Intent.REFUND, Intent.RETURN, Intent.CANCEL}
    assert not result.co_detected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("不打算换货，退货 ORD1001，原因是瑕疵", [Intent.RETURN]),
        ("不退货，退款 ORD1001，原因是尺寸不合适", [Intent.REFUND]),
        ("不满意，不换了，退款 ORD1001，原因是尺寸不合适", [Intent.REFUND]),
        ("不申请换货，我要退货 ORD1001，原因是瑕疵", [Intent.RETURN]),
        ("不退款，退货政策是什么", [Intent.POLICY]),
        (
            "I do not want to exchange it, return order ORD1001 because damaged",
            [Intent.RETURN],
        ),
        ("Do not exchange it, but refund order ORD1001 because damaged", [Intent.REFUND]),
        (
            "A refund is not necessary for order ORD1001, return order ORD1001 because it does not fit",
            [Intent.RETURN],
        ),
        (
            "I no longer want a refund for order ORD1001. Return order ORD1001 because damaged",
            [Intent.RETURN],
        ),
        ("Forget the refund for order ORD1001; just track it", [Intent.TRACK_SHIPPING]),
        # The refusal names something that is no request cue (an exchange, an
        # invoice), so the clauses were merged and the request was lost.
        ("不想换货，退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不用换货，退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不需要换货，退货 ORD1001，原因是尺寸不合适", [Intent.RETURN]),
        ("别换货，退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不需要发票，帮我退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不要发票，只查一下 ORD1001 到哪了", [Intent.TRACK_SHIPPING]),
        ("我不想麻烦你们，退货 ORD1001，原因是尺寸不合适", [Intent.RETURN]),
        # Whatever separates the refusal from the request: a comma before a
        # request that opens with no cue, a space, or nothing at all. Merged
        # into one span, the refusal blocked the request after it.
        ("不退货，可以退款吗", [Intent.REFUND]),
        ("不退货，能退款吗 ORD1001", [Intent.REFUND]),
        ("不想换货，想退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不换货，麻烦退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不打算换货，只想退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不换货 退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不换货退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不退货退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不换货我要退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不换货请退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不换货只想退货 ORD1001，原因是尺寸不合适", [Intent.RETURN]),
        ("不换货了退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("不用退货可以退款吗", [Intent.REFUND]),
        # The request asks for the other write, whichever one scored first
        # while both shared a span.
        ("不退款退货 ORD1001，原因是尺寸不合适", [Intent.RETURN]),
        # The negation follows the write ("退款不是我要的").
        ("退款不是我要的，我要换货 ORD1001，原因是尺寸不合适", [Intent.RETURN]),
        ("退货不是我的意思，退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("退款不是我要的，查一下 ORD1001 到哪了", [Intent.TRACK_SHIPPING]),
        ("换货不是我要的，退款 ORD1001，原因是损坏", [Intent.REFUND]),
        ("Not a refund. Return order ORD1001 because damaged", [Intent.RETURN]),
        ("Refund is not what I need, just track order ORD1001", [Intent.TRACK_SHIPPING]),
        (
            "This is not a refund, return order ORD1001 because it does not fit",
            [Intent.RETURN],
        ),
        # A write disavowed in favour of another one ("不是退款，是退货"). The
        # disavowed write was staged, and the one asked for was lost.
        ("不是退款，是退货 ORD1001，原因是尺寸不合适", [Intent.RETURN]),
        ("不是退款，是换货 ORD1001，原因是尺寸不合适", [Intent.RETURN]),
        ("我的意思不是退款，是换货 ORD1002，原因是尺寸不合适", [Intent.RETURN]),
        (
            "帮我查一下 ORD1001 到哪了，不是退款，是退货 ORD1002，原因是尺寸不合适",
            [Intent.TRACK_SHIPPING, Intent.RETURN],
        ),
    ],
)
async def test_request_after_a_refused_write_is_kept(query: str, expected: list[Intent]) -> None:
    # The refused write was taken for a description of the request after it:
    # both clauses became one blocked span, and the request was silently lost.
    result = await RuleBasedIntentDetector().detect_multi(query)
    found = requests(result, query)
    assert [intent for intent, _ in found] == expected
    assert result.primary_query != query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query", ["不退款怎么办", "商家不退款怎么办", "不退货的话怎么退款", "不能退款怎么办"]
)
async def test_advice_about_a_refused_write_stays_a_knowledge_answer(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.speech_act == "informational"
    assert result.primary.intent is Intent.FAQ
    assert not result.co_detected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        # Deferred, hypothetical or conditional: the clause still holds the
        # request after it, and nothing is staged.
        "明天再说，帮我退货 ORD1001，原因是损坏",
        "Maybe exchange it, return order ORD1001 because damaged",
        "明天换货，帮我查一下 ORD1001 到哪了",
        "不需要换货的话，退款 ORD1001，原因是损坏",
        "以后再换货，退货政策是什么",
    ],
)
async def test_clause_that_is_no_refusal_still_holds_the_next_request(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    # One span: the whole message is held back, and nothing is staged.
    assert result.primary.intent in {Intent.UNKNOWN, Intent.POLICY}
    assert not result.primary_query and not result.co_detected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query", ["再不退款我就投诉", "不退款就投诉", "不退款的话我就投诉", "再不退款就投诉"]
)
async def test_threat_to_complain_keeps_the_refund_request(query: str) -> None:
    # A threat states a demand, not a refusal (see f723874).
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert [intent for intent, _ in requests(result, query)] == [Intent.REFUND]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Refund order A, actually return my shoes",
        "我要退款，不对，我要退货",
    ],
)
async def test_correction_replaces_the_earlier_request(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.RETURN
    assert result.co_detected == []
    assert result.primary_query and result.primary_query in query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "订单 ORD1001 有质量问题，我要退款",
        "The order ORD1001 is damaged, refund please",
    ],
)
async def test_entity_context_before_action_stays_one_request(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.REFUND
    assert not result.co_detected
    assert (result.primary_query or query) == query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "clause"),
    [
        ("查一下 ORD1001", "查一下 ORD1001"),
        ("查 ORD1001", "查 ORD1001"),
        ("查询 ORD1001", "查询 ORD1001"),
        ("看一下 ORD1001", "看一下 ORD1001"),
        ("看看 ORD1001", "看看 ORD1001"),
        ("请问 ORD1001 在哪", "请问 ORD1001 在哪"),
        ("ORD1001 在哪", "ORD1001 在哪"),
        ("麻烦查一下 ORD1001", "麻烦查一下 ORD1001"),
        ("帮我查一下 ORD1001", "帮我查一下 ORD1001"),
        ("check ORD1001", "check ORD1001"),
        ("look up ORD1001", "look up ORD1001"),
        ("where is ORD1001", "where is ORD1001"),
        ("where ORD1001", "where ORD1001"),
        # What stands before the clause is no part of the lookup: its order
        # is not one to look up.
        ("我昨天买了东西，查一下 ORD1001", "查一下 ORD1001"),
        ("ORD1001 到货了吗，查一下 ORD1002", "查一下 ORD1002"),
    ],
)
async def test_lookup_clause_is_a_read_of_the_order_it_names(query: str, clause: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.QUERY_ORDER
    assert result.co_detected == []
    assert (result.primary_query or query) == clause
    assert find_order_ids(result.primary_query or query) == find_order_ids(clause)


@pytest.mark.asyncio
async def test_lookup_of_several_orders_is_one_read_per_order() -> None:
    result = await RuleBasedIntentDetector().detect_multi("查一下 ORD1001 和 ORD1002")
    frames = [(result.primary.intent, result.entity_index)]
    frames += [(item.intent, item.entity_index) for item in result.co_detected]
    assert frames == [(Intent.QUERY_ORDER, 0), (Intent.QUERY_ORDER, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # A label the rules give stands: a shipping question is no order read.
        ("track ORD1001", Intent.TRACK_SHIPPING),
        ("查一下 ORD1001 到哪了", Intent.TRACK_SHIPPING),
        ("怎么查 ORD1001", Intent.FAQ),
        # A question about the past, an acknowledgement and a refusal open no
        # read.
        ("查一下 ORD1002 退款了吗", Intent.REFUND),
        ("好的，查一下 ORD1002", Intent.CONFIRM),
        ("不用查 ORD1001", Intent.UNKNOWN),
        # A quoted lookup and a report of one are mentions, not reads.
        ('"查一下 ORD1001"', Intent.UNKNOWN),
        ("查不到 ORD1001", Intent.UNKNOWN),
    ],
)
async def test_lookup_clause_keeps_the_label_the_rules_give_it(
    query: str, expected: Intent
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is expected
    assert result.primary_query == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # A lookup before the request.
        (
            "查一下 ORD1001，退款 ORD1002，原因是损坏",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.REFUND, "退款 ORD1002，原因是损坏")],
        ),
        (
            "查一下 ORD1001，退货 ORD1002，原因是尺寸不合适",
            [
                (Intent.QUERY_ORDER, "查一下 ORD1001"),
                (Intent.RETURN, "退货 ORD1002，原因是尺寸不合适"),
            ],
        ),
        (
            "麻烦查一下 ORD1001，退款 ORD1002，原因是损坏",
            [
                (Intent.QUERY_ORDER, "麻烦查一下 ORD1001"),
                (Intent.REFUND, "退款 ORD1002，原因是损坏"),
            ],
        ),
        (
            "ORD1001 在哪，退款 ORD1002，原因是损坏",
            [(Intent.QUERY_ORDER, "ORD1001 在哪"), (Intent.REFUND, "退款 ORD1002，原因是损坏")],
        ),
        (
            "look up ORD1001, refund ORD1002 because damaged",
            [
                (Intent.QUERY_ORDER, "look up ORD1001"),
                (Intent.REFUND, "refund ORD1002 because damaged"),
            ],
        ),
        (
            "我昨天买了东西，查一下 ORD1001，退款 ORD1002",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "查一下 ORD1001 到货了没，退货 ORD1002",
            [(Intent.QUERY_ORDER, "查一下 ORD1001 到货了没"), (Intent.RETURN, "退货 ORD1002")],
        ),
        # A statement about another order before the request states no task.
        ("ORD1001 到货了，退款 ORD1002，原因是损坏", [(Intent.REFUND, "退款 ORD1002，原因是损坏")]),
        ("查不到 ORD1001，退款 ORD1002，原因是损坏", [(Intent.REFUND, "退款 ORD1002，原因是损坏")]),
        ("ORD1001 到货了吗，退款 ORD1002", [(Intent.REFUND, "退款 ORD1002")]),
        ("和 ORD1001 一样坏了，退款 ORD1002", [(Intent.REFUND, "退款 ORD1002")]),
        ("ORD1001 arrived and refund ORD1002", [(Intent.REFUND, "refund ORD1002")]),
        (
            "ORD1001 arrived, refund ORD1002 because damaged",
            [(Intent.REFUND, "refund ORD1002 because damaged")],
        ),
        ("我收到的 ORD1001 是坏的，帮我退货 ORD1002", [(Intent.RETURN, "帮我退货 ORD1002")]),
        (
            "我收到的 ORD1001 是坏的，查一下 ORD1002 到哪了",
            [(Intent.TRACK_SHIPPING, "查一下 ORD1002 到哪了")],
        ),
    ],
)
async def test_lead_in_naming_another_order_is_no_part_of_the_request(
    query: str, expected: list[tuple[Intent, str]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    # Glued to the request, the lead-in's order was the first order of the
    # frame: the request took it for its own.
    assert requests(result, query) == expected


@pytest.mark.asyncio
async def test_lookup_of_several_orders_before_a_request_keeps_each_order() -> None:
    result = await RuleBasedIntentDetector().detect_multi("查一下 ORD1001 和 ORD1002，退款 ORD1003")
    frames = [(result.primary.intent, result.entity_index, result.primary_query)]
    frames += [
        (item.intent, item.entity_index, result.primary_query) for item in result.co_detected[:1]
    ]
    frames += [(item.intent, item.entity_index, item.query) for item in result.co_detected[1:]]
    assert frames == [
        (Intent.QUERY_ORDER, 0, "查一下 ORD1001 和 ORD1002"),
        (Intent.QUERY_ORDER, 1, "查一下 ORD1001 和 ORD1002"),
        (Intent.REFUND, 0, "退款 ORD1003"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # The request names no order of its own: the lead-in is its context.
        ("ORD1001 到货了，退款", [(Intent.REFUND, "ORD1001 到货了，退款")]),
        ("我收到的 ORD1001 是坏的，退货", [(Intent.RETURN, "我收到的 ORD1001 是坏的，退货")]),
        (
            "ORD1001 坏了，ORD1002 也坏了，退货",
            [(Intent.RETURN, "ORD1001 坏了，ORD1002 也坏了，退货")] * 2,
        ),
        # The request after the enumeration keeps its own order.
        (
            "ORD1001 到货了，退款，查订单 ORD1002",
            [(Intent.REFUND, "ORD1001 到货了，退款"), (Intent.QUERY_ORDER, "查订单 ORD1002")],
        ),
        # A condition keeps the request in its clause.
        ("如果 ORD1001 坏了，退款 ORD1002", [(Intent.REFUND, "如果 ORD1001 坏了，退款 ORD1002")]),
        # The same order: the lead-in stays the context of the request, and
        # a lookup stays glued to a request that names no order of its own.
        (
            "ORD1001 坏了，退款 ORD1001，原因是损坏",
            [(Intent.REFUND, "ORD1001 坏了，退款 ORD1001，原因是损坏")],
        ),
        ("查一下 ORD1001，退款", [(Intent.REFUND, "查一下 ORD1001，退款")]),
        ("查一下 ORD1001，退货", [(Intent.RETURN, "查一下 ORD1001，退货")]),
    ],
)
async def test_lead_in_stays_with_a_request_that_names_no_other_order(
    query: str, expected: list[tuple[Intent, str]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert requests(result, query) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "查一下 ORD1001，退款 ORD1001，原因是损坏",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.REFUND, "退款 ORD1001，原因是损坏")],
        ),
        (
            "查一下 ORD1001，查订单 ORD1001",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.QUERY_ORDER, "查订单 ORD1001")],
        ),
    ],
)
async def test_lookup_and_a_request_for_the_same_order_are_two_requests(
    query: str, expected: list[tuple[Intent, str]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    # Glued to the request, the lookup was not served at all.
    assert requests(result, query) == expected


@pytest.mark.parametrize(
    "query,expected",
    [
        (
            "查一下 ORD1001，查一下 ORD1002",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.QUERY_ORDER, "查一下 ORD1002")],
        ),
        (
            "查一下 ORD1001，看一下 ORD1002",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.QUERY_ORDER, "看一下 ORD1002")],
        ),
        (
            "查一下 ORD1001，再查一下 ORD1002",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.QUERY_ORDER, "查一下 ORD1002")],
        ),
        (
            "ORD1001 在哪，ORD1002 在哪",
            [(Intent.QUERY_ORDER, "ORD1001 在哪"), (Intent.QUERY_ORDER, "ORD1002 在哪")],
        ),
        (
            "查一下 ORD1001，看一下 ORD1002 的物流",
            [
                (Intent.QUERY_ORDER, "查一下 ORD1001"),
                (Intent.TRACK_SHIPPING, "看一下 ORD1002 的物流"),
            ],
        ),
    ],
)
async def test_two_lookups_side_by_side_are_two_reads(
    query: str, expected: list[tuple[Intent, str]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    # Neither clause holds a request cue, so the second stayed glued to the
    # first and only the first order was read.
    assert requests(result, query) == expected


async def test_lookup_and_a_tracking_question_about_it_stay_one_request() -> None:
    query = "查一下 ORD1001，看一下它到哪了"
    result = await RuleBasedIntentDetector().detect_multi(query)
    # The tracking question names no order of its own: it asks about the one
    # the lookup names.
    assert requests(result, query) == [(Intent.TRACK_SHIPPING, query)]


@pytest.mark.asyncio
async def test_unknown_slot_answer_is_retained_before_new_request() -> None:
    query = "damaged; also query order ORD1002"
    result = await RuleBasedIntentDetector().detect_multi(
        query,
        {
            "current_intent": "refund",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": ["reason"],
            "task_executed": False,
        },
    )
    assert result.primary.intent is Intent.UNKNOWN
    assert result.primary_query == "damaged"
    assert [(item.intent, item.query) for item in result.co_detected] == [
        (Intent.QUERY_ORDER, "query order ORD1002")
    ]


@pytest.mark.asyncio
async def test_entity_comma_is_not_a_clause_boundary() -> None:
    query = "Return my shoes, size large"
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.RETURN
    assert result.primary_query == ""
    assert result.co_detected == []


@pytest.mark.asyncio
async def test_rule_clause_classifier_receives_context(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = RuleBasedIntentDetector()
    original = detector.detect_with_confidence
    spy = AsyncMock(side_effect=original)
    monkeypatch.setattr(detector, "detect_with_confidence", spy)
    context = {"current_intent": "refund", "filled_slots": {"order_id": "A"}}
    await detector.detect_multi("Refund order A; return my shoes", context)
    assert spy.await_count >= 2
    assert all(call.args[1] is context for call in spy.await_args_list)


@pytest.mark.asyncio
async def test_default_detector_remains_single_compatible() -> None:
    class LegacyDetector(IntentDetector):
        async def detect(self, query: str, context: dict[str, Any] | None = None) -> Intent:
            return Intent.GENERAL_KNOWLEDGE

        async def detect_with_confidence(
            self, query: str, context: dict[str, Any] | None = None
        ) -> IntentResult:
            return IntentResult(Intent.GENERAL_KNOWLEDGE, 0.8)

    result = await LegacyDetector().detect_multi("What is gravity?")
    assert result.primary.intent is Intent.GENERAL_KNOWLEDGE
    assert result.primary_query == ""
    assert not result.co_detected


@pytest.mark.asyncio
async def test_detector_does_not_silently_truncate_requests() -> None:
    query = "; ".join(f"Refund order {letter}" for letter in "ABCDE")
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert len(requests(result, query)) == 5


@pytest.mark.asyncio
async def test_llm_accepts_anchored_same_intent_requests_and_context() -> None:
    query = "Refund order A; refund order B"
    service = model(
        verdict(co=[{"intent": "refund", "query": "refund order B", "confidence": 0.8}])
    )
    detector = LLMIntentDetector(service)
    context = {"current_intent": "return", "filled_slots": {"order_id": "B"}}
    result = await detector.detect_multi(query, context)
    assert requests(result, query) == [
        (Intent.REFUND, "Refund order A"),
        (Intent.REFUND, "refund order B"),
    ]
    assert result.co_detected[0].method == "llm"
    assert service.generate.call_args is not None
    prompt = service.generate.call_args.kwargs["messages"][-1].content
    assert "return" in prompt and "order_id" in prompt and query in prompt


INVALID_RESPONSES = [
    "refund",
    '{"primary":"refund",',
    'prefix {"primary":"refund"}',
    "[]",
    "null",
    "42",
    '"refund"',
    verdict(primary="invented"),
    verdict(primary="unknown"),
    verdict(primary_query="Refund order Z"),
    verdict(co=["return"]),
    verdict(co=[{"intent": "invented", "query": "return my shoes", "confidence": 0.8}]),
    verdict(co=[{"intent": "return", "query": "", "confidence": 0.8}]),
    verdict(co=[{"intent": "return", "query": "RETURN MY SHOES", "confidence": 0.8}]),
    verdict(co=[{"intent": "refund", "query": "Refund order A", "confidence": 0.8}]),
    verdict().replace("0.9", "NaN"),
    verdict().replace("0.9", "Infinity"),
    verdict().replace("0.9", "true"),
    verdict().replace("0.9", '"0.9"'),
    verdict().replace("0.9", "1.5"),
    verdict().replace("0.9", "-0.1"),
    verdict() + " " * 20000,
    verdict().replace('"confidence": 0.9', '"confidence": 0.9, "confidence": 0.1'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", INVALID_RESPONSES)
async def test_llm_invalid_json_fails_closed_without_substring_fallback(
    content: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = LLMIntentDetector(model(content))
    monkeypatch.setattr(
        detector,
        "_parse_response",
        Mock(side_effect=AssertionError("legacy substring parser called")),
    )
    result = await detector.detect_multi("Refund order A; return my shoes")
    assert result.primary.intent is Intent.UNKNOWN
    assert result.primary.confidence == 0
    assert result.co_detected == []
    assert result.primary_query == ""
    assert result.primary.metadata is not None
    assert result.primary.metadata["invalid_response"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "label", [intent.value for intent in Intent if intent is not Intent.UNKNOWN]
)
async def test_llm_multi_preserves_all_enum_categories(label: str) -> None:
    query = {
        "refund": "Refund order A",
        "return": "Return my shoes",
        "query_order": "Check order A",
        "track_shipping": "Track my parcel",
        "complaint": "File a complaint",
        "confirm": "Confirm",
        "cancel": "Cancel",
        "handoff": "Connect me to a human",
    }.get(label, "What is gravity?")
    result = await LLMIntentDetector(model(verdict(label, query))).detect_multi(query)
    assert result.primary.intent.value == label


@pytest.mark.asyncio
async def test_llm_prompt_includes_general_world_knowledge() -> None:
    detector = LLMIntentDetector(model(verdict("general_knowledge", "What is gravity?")))
    assert "general_knowledge" in detector._build_multi_intent_system_prompt()
    result = await detector.detect_multi("What is gravity?")
    assert result.primary.intent is Intent.GENERAL_KNOWLEDGE


@pytest.mark.asyncio
async def test_hybrid_checks_mixed_request_despite_high_rule_confidence() -> None:
    query = "我要退款; what is gravity?"
    service = model(
        verdict(
            "refund",
            "我要退款",
            [{"intent": "general_knowledge", "query": "what is gravity?", "confidence": 0.9}],
        )
    )
    hybrid = HybridIntentDetector(RuleBasedIntentDetector(), LLMIntentDetector(service))
    context = {"current_intent": "refund"}
    result = await hybrid.detect_multi(query, context)
    service.generate.assert_awaited_once()
    assert requests(result, query) == [
        (Intent.REFUND, "我要退款"),
        (Intent.GENERAL_KNOWLEDGE, "what is gravity?"),
    ]


@pytest.mark.asyncio
async def test_hybrid_uses_one_complete_verdict_not_union() -> None:
    rules = RuleBasedIntentDetector()
    service = model(verdict("faq", "how do I refund"))
    result = await HybridIntentDetector(rules, LLMIntentDetector(service), 1.1).detect_multi(
        "how do I refund"
    )
    assert result.primary.intent is Intent.FAQ
    assert not result.co_detected


@pytest.mark.asyncio
async def test_hybrid_invalid_llm_cannot_restore_whole_query_write() -> None:
    service = model('{"primary":"refund",')
    result = await HybridIntentDetector(
        RuleBasedIntentDetector(), LLMIntentDetector(service)
    ).detect_multi("Do not refund order A")
    assert result.primary.intent not in {Intent.REFUND, Intent.RETURN, Intent.CANCEL}
    assert not result.co_detected


@pytest.mark.asyncio
async def test_hybrid_outage_preserves_scoped_rule_requests() -> None:
    service = model("")
    service.generate.side_effect = ExternalServiceError(service="test", message="offline")
    result = await HybridIntentDetector(
        RuleBasedIntentDetector(), LLMIntentDetector(service)
    ).detect_multi("我要退款; return my shoes")
    assert result.primary_query == "我要退款"
    assert [(item.intent, item.query) for item in result.co_detected] == [
        (Intent.RETURN, "return my shoes")
    ]
    assert result.primary.metadata is not None
    assert result.primary.metadata["fallback"] == "llm_unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,span",
    [
        ("Do not refund order A", "refund order A"),
        ('He said "refund order A"', "refund order A"),
        ("Refund order A, actually return my shoes", "Refund order A"),
        ("return policy", "return"),
        ("how do I refund", "refund"),
    ],
)
async def test_llm_cannot_clip_negative_quoted_corrected_or_informational_scope(
    query: str, span: str
) -> None:
    result = await LLMIntentDetector(model(verdict("refund", span))).detect_multi(query)
    assert result.primary.intent is Intent.UNKNOWN
    assert not result.co_detected


@pytest.mark.asyncio
async def test_llm_anchor_uses_occurrence_not_same_text_in_another_clause() -> None:
    query = "Do not refund order A; refund order A"
    content = verdict(
        "refund",
        "refund order A",
        [{"intent": "refund", "query": "refund order A", "confidence": 0.8}],
    )
    result = await LLMIntentDetector(model(content)).detect_multi(query)
    assert result.primary.intent is Intent.UNKNOWN


@pytest.mark.asyncio
async def test_negation_covers_coordinated_actions() -> None:
    result = await RuleBasedIntentDetector().detect_multi(
        "Do not refund order A and return my shoes"
    )
    assert result.primary.intent is Intent.UNKNOWN
    assert not result.co_detected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        'He said "refund order A"',
        'Explain the phrase "return my shoes"',
        "She wrote “cancel my order”",
    ],
)
async def test_llm_full_quoted_mention_is_not_an_action(query: str) -> None:
    result = await LLMIntentDetector(model(verdict("refund", query))).detect_multi(query)
    assert result.primary.intent is Intent.UNKNOWN


@pytest.mark.asyncio
async def test_llm_all_context_fields_are_forwarded() -> None:
    service = model(verdict("faq", "How do I refund?"))
    context = {
        "current_intent": "return",
        "filled_slots": {"order_id": "A"},
        "previous_messages": [{"role": "user", "content": "Earlier distinct context"}],
    }
    await LLMIntentDetector(service).detect_multi("How do I refund?", context)
    assert service.generate.call_args is not None
    user_prompt = service.generate.call_args.kwargs["messages"][-1].content
    assert "Earlier distinct context" in user_prompt
    assert "order_id" in user_prompt


@pytest.mark.asyncio
async def test_hybrid_uses_confident_mixed_verdict_not_primary_score_alone() -> None:
    service = model(
        json.dumps(
            {
                "primary": "refund",
                "confidence": 0.8,
                "primary_query": "我要退款",
                "co_detected": [
                    {"intent": "general_knowledge", "query": "what is gravity?", "confidence": 0.8}
                ],
            }
        )
    )
    result = await HybridIntentDetector(
        RuleBasedIntentDetector(), LLMIntentDetector(service)
    ).detect_multi("我要退款; what is gravity?")
    assert [item.intent for item in result.co_detected] == [Intent.GENERAL_KNOWLEDGE]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("我要退款并且查物流", [Intent.REFUND, Intent.TRACK_SHIPPING]),
        ("Refund order A, no, return my shoes", [Intent.RETURN]),
        ("Refund order A. return my shoes", [Intent.REFUND, Intent.RETURN]),
        # A statement form in one sentence does not turn the next request
        # into part of a question: both are requests.
        (
            "有必要退货 ORD1001，原因是尺寸不合适。退款 ORD1002，原因是损坏",
            [Intent.RETURN, Intent.REFUND],
        ),
        (
            "应该退款 ORD1001，原因是损坏。退货 ORD1002，原因是尺寸不合适",
            [Intent.REFUND, Intent.RETURN],
        ),
    ],
)
async def test_explicit_connectors_correction_and_lowercase_sentence(
    query: str, expected: list[Intent]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert [intent for intent, _ in requests(result, query)] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("track it, then refund it because damaged", [Intent.TRACK_SHIPPING, Intent.REFUND]),
        (
            "Track order ORD1001, then refund order ORD1002 because damaged",
            [Intent.TRACK_SHIPPING, Intent.REFUND],
        ),
        (
            "I want to track order ORD1001, then I want to refund it because damaged",
            [Intent.TRACK_SHIPPING, Intent.REFUND],
        ),
        ("不要退款 ORD1001，查一下它到哪了", [Intent.TRACK_SHIPPING]),
        ("先不退款 ORD1001，查一下这个订单", [Intent.QUERY_ORDER]),
        # A contrastive "just" or 只 introduces the next request as well. The
        # refused write and the read formed one span, which the refusal blocked.
        ("不要退款 ORD1001，只查一下它到哪了", [Intent.TRACK_SHIPPING]),
        ("不打算退款 ORD1001，只查一下到哪了", [Intent.TRACK_SHIPPING]),
        ("无需退款，只查物流", [Intent.TRACK_SHIPPING]),
        ("不要发票，只查一下 ORD1001 到哪了", [Intent.TRACK_SHIPPING]),
        ("Do not refund order ORD1001, just track it", [Intent.TRACK_SHIPPING]),
        ("Do not refund order ORD1001 and just track it", [Intent.TRACK_SHIPPING]),
        ("No refund for order ORD1001, just track it", [Intent.TRACK_SHIPPING]),
        (
            "I do not want a refund for order ORD1001 and just track it",
            [Intent.TRACK_SHIPPING],
        ),
        ("Neither refund nor return order ORD1001, just track it", [Intent.TRACK_SHIPPING]),
        # The clause before "just" is a skipped write, not a request.
        ("Skip the refund, just track order ORD1001", [Intent.TRACK_SHIPPING]),
        ("I would skip the refund for order ORD1001 and just track it", [Intent.TRACK_SHIPPING]),
    ],
)
async def test_request_after_a_comma_connector_is_not_lost(
    query: str, expected: list[Intent]
) -> None:
    # A sequencing connector, or a bare 查, still introduces the next request.
    # One merged frame answers the first request and silently drops the rest.
    result = await RuleBasedIntentDetector().detect_multi(query)
    found = requests(result, query)
    assert [intent for intent, _ in found] == expected
    assert all(span and span in query for _, span in found)
    assert result.primary_query != query


@pytest.mark.parametrize(
    "query,expected",
    [
        (
            "Track order ORD1001, then refund it because damaged",
            ["Track order ORD1001", "refund it because damaged"],
        ),
        ("不要退款 ORD1001，查一下它到哪了", ["不要退款 ORD1001", "查一下它到哪了"]),
        ("不要退款 ORD1001，只查一下它到哪了", ["不要退款 ORD1001", "查一下它到哪了"]),
        ("Do not refund order ORD1001, just track it", ["Do not refund order ORD1001", "track it"]),
    ],
)
def test_comma_connector_belongs_to_the_boundary(query: str, expected: list[str]) -> None:
    # The connector is not part of either request.
    assert request_spans(query) == expected


@pytest.mark.parametrize(
    "query,expected",
    [
        (
            "我要退货 ORD1001，再退款 ORD1002",
            [(Intent.RETURN, "我要退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退款 ORD1001，再退货 ORD1002",
            [(Intent.REFUND, "退款 ORD1001"), (Intent.RETURN, "退货 ORD1002")],
        ),
        (
            "查一下 ORD1001，再退款 ORD1002",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "查一下 ORD1001，再查一下 ORD1002",
            [(Intent.QUERY_ORDER, "查一下 ORD1001"), (Intent.QUERY_ORDER, "查一下 ORD1002")],
        ),
        (
            "退货 ORD1001，再帮我查一下 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.QUERY_ORDER, "帮我查一下 ORD1002")],
        ),
        (
            "我要退货 ORD1001， 再退款 ORD1002",
            [(Intent.RETURN, "我要退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退款 ORD1001，再退货 ORD1002，原因是尺寸不合适",
            [(Intent.REFUND, "退款 ORD1001"), (Intent.RETURN, "退货 ORD1002，原因是尺寸不合适")],
        ),
        # A closed list of sequencing words; each still needs a request cue.
        (
            "退货 ORD1001，接着退款 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退货 ORD1001，还要退款 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退货 ORD1001，也要退款 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退货 ORD1001，也想退款 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退货 ORD1001，还得退款 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退货 ORD1001，而且要退款 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
        (
            "退货 ORD1001，而且退款 ORD1002",
            [(Intent.RETURN, "退货 ORD1001"), (Intent.REFUND, "退款 ORD1002")],
        ),
    ],
)
async def test_sequencing_word_after_a_comma_opens_the_next_request(
    query: str, expected: list[tuple[Intent, str]]
) -> None:
    # One frame read "退货 ORD1001，再退款 ORD1002" as two refunds, the first
    # for ORD1001: the return was lost and a refund staged in its place. The
    # sequencing word belongs to the boundary, like 只.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert requests(result, query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "退款 ORD1001，再说",
        "退货 ORD1001，再取消",
        "如果需要，再退款 ORD1001",
        "如果 ORD1001 坏了，再退款 ORD1001",
        "要是明天还没到，再退货 ORD1002",
        "我考虑一下，再退款 ORD1001",
        "不退款了，再想想",
        "ORD1001 再退款也不迟",
    ],
)
async def test_sequencing_word_keeps_a_condition_a_softener_and_a_lead_in_whole(
    query: str,
) -> None:
    # A condition owns its consequent, a softener and a cue-less lead-in belong
    # to the request after them, and a word that opens no request is no boundary.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert not result.co_detected and not result.primary_query


async def test_sequencing_word_inside_a_condition_keeps_it_conditional() -> None:
    result = await RuleBasedIntentDetector().detect_multi("如果 ORD1001 坏了，再退款 ORD1001")
    assert result.primary.intent is Intent.REFUND and result.speech_act == "conditional"


@pytest.mark.parametrize(
    "query,expected",
    [
        ("不要退货了，再退款 ORD1002", [(Intent.REFUND, "退款 ORD1002")]),
        ("不退货了，再退款 ORD1002", [(Intent.REFUND, "退款 ORD1002")]),
        ("别取消，再退款 ORD1001", [(Intent.REFUND, "退款 ORD1001")]),
        ("不用了，再退款 ORD1001", [(Intent.REFUND, "退款 ORD1001")]),
    ],
)
async def test_request_after_a_refused_write_and_a_sequencing_word_is_kept(
    query: str, expected: list[tuple[Intent, str]]
) -> None:
    # One span: the refusal blocked the request after it as well.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert requests(result, query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "不要再退款了",
        "不再退款",
        "不要再退款 ORD1001",
        "不要退货了，再想想",
        "别取消，再想想",
    ],
)
async def test_refused_write_stays_blocked_around_a_sequencing_word(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.UNKNOWN and not result.co_detected


@pytest.mark.parametrize(
    "query,expected",
    [
        (
            "不是退款，是退货 ORD1001，原因是尺寸不合适",
            ["不是退款", "是退货 ORD1001，原因是尺寸不合适"],
        ),
        (
            "帮我查一下 ORD1001 到哪了，不是退款，是退货 ORD1002，原因是尺寸不合适",
            ["帮我查一下 ORD1001 到哪了", "不是退款", "是退货 ORD1002，原因是尺寸不合适"],
        ),
    ],
)
def test_disavowed_write_ends_before_its_replacement(query: str, expected: list[str]) -> None:
    # The disavowed write and the replacement are two spans. A correction marker
    # would drop the whole text before the replacement, including a condition.
    assert request_spans(query) == expected


@pytest.mark.parametrize(
    "query,expected",
    [
        (
            "可以。另外帮我退货 ORD1002，原因是尺寸不合适",
            ["可以。", "帮我退货 ORD1002，原因是尺寸不合适"],
        ),
        (
            "需要。帮我退货 ORD1002，原因是尺寸不合适",
            ["需要。", "帮我退货 ORD1002，原因是尺寸不合适"],
        ),
        (
            "方便。另外帮我退货 ORD1002，原因是尺寸不合适",
            ["方便。", "帮我退货 ORD1002，原因是尺寸不合适"],
        ),
    ],
)
def test_bare_confirmation_word_is_its_own_span(query: str, expected: list[str]) -> None:
    # 可以 answers a pending confirmation; it does not soften the request after
    # it. Taken for a softener clause, it glued both into one span and the
    # approved write stayed on the stack.
    assert request_spans(query) == expected


@pytest.mark.asyncio
async def test_confirmation_before_another_request_confirms_and_stages_the_next() -> None:
    result = await RuleBasedIntentDetector().detect_multi(
        "可以。另外帮我退货 ORD1002，原因是尺寸不合适"
    )
    assert result.primary.intent is Intent.CONFIRM
    assert result.co_detected[0].intent is Intent.RETURN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "如果 ORD1001 坏了，不是退款，是换货",
        "如果 ORD1001 坏了，不是退款，是退货 ORD1001，原因是尺寸不合适",
    ],
)
async def test_disavowal_inside_a_conditional_message_stays_one_frame(query: str) -> None:
    # The condition owns the disavowal and its replacement, so no unconditional
    # write splits off. The frame stays conditional: admission offers the status
    # check first, and the disavowed write is blocked inside it.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.speech_act == "conditional"
    assert not result.primary_query and not result.co_detected
    assert is_blocked_request(query)


@pytest.mark.parametrize(
    "query,expected",
    [
        # "just" narrows the request itself; it separates nothing.
        ("Please, just track it", ["Please, just track it"]),
        ("I want to refund order ORD1001, just the shipping fee", None),
    ],
)
def test_just_inside_one_request_keeps_it_whole(query: str, expected: list[str] | None) -> None:
    assert request_spans(query) == (expected or [query])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "If it arrives damaged, then refund order ORD1001",
        "If it hasn't arrived by Friday, then cancel it",
    ],
)
async def test_condition_keeps_a_consequent_introduced_by_then(query: str) -> None:
    # Splitting the clause would turn a conditional into an unconditional action.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.speech_act == "conditional"
    assert result.co_detected == []
    assert not result.primary_query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("If it is damaged. Refund order ORD1001 because defective", Intent.REFUND),
        ("If it is damaged; refund order ORD1001 because defective", Intent.REFUND),
        ("If it is damaged\nRefund order ORD1001 because defective", Intent.REFUND),
        ("If ORD1001 is damaged. Refund it because defective", Intent.REFUND),
        ("如果 ORD1001 坏了，然后退款 ORD1001", Intent.REFUND),
        ("如果 ORD1001 坏了，另外退货 ORD1001", Intent.RETURN),
        ("如果 ORD1001 坏了。退款 ORD1001", Intent.REFUND),
        ("如果 ORD1001 坏了；退货 ORD1001，原因是损坏", Intent.RETURN),
        ("如果 ORD1001 坏了\n退款 ORD1001，原因是损坏", Intent.REFUND),
        ("要是三天内到不了，然后就退货 ORD1002", Intent.RETURN),
    ],
)
async def test_condition_keeps_its_consequent_across_a_sentence_end(
    query: str, expected: Intent
) -> None:
    # The consequent may open after a period, a line break or a standalone
    # conjunction. Splitting there turned the conditional into an action.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is expected
    assert result.speech_act == "conditional"
    assert result.co_detected == []
    assert not result.primary_query


@pytest.mark.parametrize(
    "query,expected",
    [
        # The condition clause already states a request of its own.
        (
            "If ORD1001 has already shipped, refund it. Track ORD1002",
            ["If ORD1001 has already shipped, refund it.", "Track ORD1002"],
        ),
        (
            "如果 ORD1001 已经发货，请退款 ORD1001。查一下 ORD1002 物流",
            ["如果 ORD1001 已经发货，请退款 ORD1001。", "查一下 ORD1002 物流"],
        ),
        (
            "Refund order ORD1001 because damaged unless it has shipped; what is your policy?",
            [
                "Refund order ORD1001 because damaged unless it has shipped",
                "what is your policy?",
            ],
        ),
        # A question is complete in itself, whatever closes it.
        (
            "What happens if it is damaged. Refund order ORD1001",
            ["What happens if it is damaged.", "Refund order ORD1001"],
        ),
        ("如果坏了怎么办？退款 ORD1001", ["如果坏了怎么办？", "退款 ORD1001"]),
        (
            "如果 ORD1001 已经发货了还能退吗\n退款 ORD1001",
            ["如果 ORD1001 已经发货了还能退吗", "退款 ORD1001"],
        ),
        # The condition keeps one clause; the request after it stays separate.
        (
            "如果 ORD1001 坏了。退款 ORD1001。查一下 ORD1002 到哪了",
            ["如果 ORD1001 坏了。退款 ORD1001。", "查一下 ORD1002 到哪了"],
        ),
        (
            "如果 ORD1001 坏了。换一个 ORD1001。查一下 ORD1002 到哪了",
            ["如果 ORD1001 坏了。换一个 ORD1001。", "查一下 ORD1002 到哪了"],
        ),
        # A request for another order than the condition's is not its consequent.
        (
            "如果 ORD1002 坏了。查一下 ORD1001 到哪了",
            ["如果 ORD1002 坏了。", "查一下 ORD1001 到哪了"],
        ),
        ("如果 ORD1002 坏了。退款 ORD1001", ["如果 ORD1002 坏了。", "退款 ORD1001"]),
    ],
)
def test_condition_keeps_only_its_own_consequent(query: str, expected: list[str]) -> None:
    assert request_spans(query) == expected


@pytest.mark.parametrize(
    "query,expected",
    [
        # The marker sits inside a complete statement, so the clause after
        # the full stop is a request of its own.
        (
            "I'm not sure if it arrived. Track order ORD1001",
            ["I'm not sure if it arrived.", "Track order ORD1001"],
        ),
        (
            "I don't know if it has shipped. Where is order ORD1001?",
            ["I don't know if it has shipped.", "Where is order ORD1001?"],
        ),
        (
            "Not sure if it is damaged. Refund order ORD1001 because damaged",
            ["Not sure if it is damaged.", "Refund order ORD1001 because damaged"],
        ),
        (
            "I asked if it can be refunded. Refund order ORD1001 because damaged",
            ["I asked if it can be refunded.", "Refund order ORD1001 because damaged"],
        ),
        (
            "Let me know if it ships. Track order ORD1001",
            ["Let me know if it ships.", "Track order ORD1001"],
        ),
        (
            "I'm happy as long as it works. Track order ORD1001",
            ["I'm happy as long as it works.", "Track order ORD1001"],
        ),
        (
            "I was wondering if it has shipped. Track order ORD1001",
            ["I was wondering if it has shipped.", "Track order ORD1001"],
        ),
        # A wish is complete in itself.
        (
            "If only it were that simple. Refund order ORD1001 because damaged",
            ["If only it were that simple.", "Refund order ORD1001 because damaged"],
        ),
        ("如果可以退就好了。帮我退货 ORD1001", ["如果可以退就好了。", "帮我退货 ORD1001"]),
        (
            "要是能早点到就好了。查一下 ORD1001 到哪了",
            ["要是能早点到就好了。", "查一下 ORD1001 到哪了"],
        ),
        (
            "如果早点到该多好。帮我查一下 ORD1001 物流",
            ["如果早点到该多好。", "帮我查一下 ORD1001 物流"],
        ),
        ("要是三天内能到就行。退款 ORD1001", ["要是三天内能到就行。", "退款 ORD1001"]),
    ],
)
def test_complete_clause_with_a_condition_keeps_the_next_request_separate(
    query: str, expected: list[str]
) -> None:
    assert request_spans(query) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("Well, if it is damaged. Refund order ORD1001 because defective", Intent.REFUND),
        ("Hi there, if it is damaged; refund order ORD1001 because defective", Intent.REFUND),
        ("Even if it is damaged. Refund order ORD1001 because defective", Intent.REFUND),
        ("要是可以退的话。退货 ORD1001，原因是损坏", Intent.RETURN),
        ("订单 ORD1001 如果坏了。退款 ORD1001", Intent.REFUND),
    ],
)
async def test_condition_that_opens_its_clause_keeps_its_consequent(
    query: str, expected: Intent
) -> None:
    # A short lead-in, a concessive opener, a closing 的话 and a Chinese topic
    # before the marker all leave the condition short of its consequent.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is expected
    assert result.speech_act == "conditional"
    assert result.co_detected == []
    assert not result.primary_query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Do not refund order ORD1001, and then track it",
        "物流信息查不到，帮我退货 ORD1001",
        "It arrived yesterday, then I checked it",
    ],
)
async def test_comma_joiner_keeps_the_scope_rules_of_the_bare_joiner(query: str) -> None:
    # A negated request joined by "and then" still covers what follows, and a
    # descriptive lead-in still belongs to the request after the comma.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert not result.co_detected
    assert not result.primary_query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "clause",
    [
        "I am not asking for a refund for ORD1001 because damaged",
        "I'm not requesting a refund for ORD1001 because damaged",
        "I do not want a refund for ORD1001 because damaged",
        "Refund order ORD1001 because damaged unless it has shipped",
        "Refund order ORD1001 provided that it has not shipped",
        "What does refund order mean?",
        "What is a refund?",
        "Explain what refund means",
    ],
)
async def test_ordinary_nonrequests_are_guarded_by_both_detectors(clause: str) -> None:
    query = clause + "; what is your policy?"
    rule = await RuleBasedIntentDetector().detect_multi(query)
    write_intents = {Intent.REFUND, Intent.RETURN, Intent.CANCEL}
    frames = [(rule.primary.intent, rule.speech_act)] + [
        (item.intent, item.speech_act) for item in rule.co_detected
    ]
    # A conditional clause may keep its write frame for admission (B3), but
    # it must never be presented as a current action request.
    assert all(
        speech_act == "conditional" for intent, speech_act in frames if intent in write_intents
    )
    assert any(intent is Intent.POLICY for intent, _ in requests(rule, query))
    # A clipped action mention must inherit the owning clause's guards too.
    span = "refund" if "refund" in clause else "Refund"
    llm = await LLMIntentDetector(model(verdict("refund", span))).detect_multi(query)
    assert llm.primary.intent is Intent.UNKNOWN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Refund order ORD1001 because it was not delivered",
        "Please refund order ORD1001 because damaged",
        "Can you refund order ORD1001 because damaged?",
        "I am asking for a refund for ORD1001 because damaged",
        "特别想退款订单A",
        "别人帮我下的订单A要退款",
        "级别最高的会员也想退款订单B",
    ],
)
async def test_legitimate_refund_requests_survive_shared_guards(query: str) -> None:
    rule = await RuleBasedIntentDetector().detect_multi(query)
    assert rule.primary.intent is Intent.REFUND
    assert rule.primary_query == ""
    llm = await LLMIntentDetector(model(verdict("refund", query))).detect_multi(query)
    assert llm.primary.intent is Intent.REFUND
    assert llm.primary_query == query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first,second,first_label,second_label",
    [
        ("Check order ORD1001", "refund order ORD1002 because damaged", "query_order", "refund"),
        ("Refund order ORD1001", "refund order ORD1002", "refund", "refund"),
        ("Refund order ORD1001", "Connect me to a human", "refund", "handoff"),
    ],
)
async def test_llm_canonicalizes_reversed_model_order(
    first: str, second: str, first_label: str, second_label: str
) -> None:
    query = first + "; " + second
    result = await LLMIntentDetector(
        model(
            verdict(
                second_label,
                second,
                [{"intent": first_label, "query": first, "confidence": 0.8}],
            )
        )
    ).detect_multi(query)
    expected = [(Intent(first_label), first), (Intent(second_label), second)]
    if second_label == "handoff":
        expected.reverse()
    assert requests(result, query) == expected
    assert result.primary.confidence == (0.9 if second_label == "handoff" else 0.8)


@pytest.mark.asyncio
async def test_llm_identical_repeated_spans_use_disjoint_occurrences() -> None:
    span = "refund order ORD1001"
    query = span + "; " + span
    result = await LLMIntentDetector(
        model(
            verdict(
                "refund",
                span,
                [{"intent": "refund", "query": span, "confidence": 0.8}],
            )
        )
    ).detect_multi(query)
    assert requests(result, query) == [(Intent.REFUND, span), (Intent.REFUND, span)]


@pytest.mark.asyncio
async def test_llm_sort_uses_validated_occurrence_after_blocked_duplicate() -> None:
    query = "Do not refund order A; Check order B; refund order A"
    result = await LLMIntentDetector(
        model(
            verdict(
                "refund",
                "refund order A",
                [
                    {"intent": "query_order", "query": "Check order B", "confidence": 0.8},
                ],
            )
        )
    ).detect_multi(query)
    assert requests(result, query) == [
        (Intent.QUERY_ORDER, "Check order B"),
        (Intent.REFUND, "refund order A"),
    ]


@pytest.mark.asyncio
async def test_llm_promotes_explicit_handoff_from_secondary() -> None:
    query = "Refund order A; Connect me to a human; Check order B"
    result = await LLMIntentDetector(
        model(
            verdict(
                "refund",
                "Refund order A",
                [
                    {"intent": "query_order", "query": "Check order B", "confidence": 0.8},
                    {"intent": "handoff", "query": "Connect me to a human", "confidence": 0.7},
                ],
            )
        )
    ).detect_multi(query)
    assert requests(result, query) == [
        (Intent.HANDOFF, "Connect me to a human"),
        (Intent.REFUND, "Refund order A"),
        (Intent.QUERY_ORDER, "Check order B"),
    ]
    assert result.primary.confidence == 0.7


# ---------------------------------------------------------------------------
# Speech-act classification (admission layer P1)
# ---------------------------------------------------------------------------


class TestClassifySpeechAct:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("I already returned order ORD1001 because damaged", "historical"),
            ("我已经退过订单 ORD1001 了", "historical"),
            ("I refunded ORD1001 last week", "historical"),
            ("我已经申请过退款了", "historical"),
            ("Should I return or refund order ORD1001 because damaged?", "alternative"),
            ("退货还是换货哪个更划算", "alternative"),
            ("If the item is damaged, refund order ORD1001", "conditional"),
            ("如果符合条件就退款 ORD1001", "conditional"),
            ("What is your return policy?", "informational"),
            ("退款政策是什么", "informational"),
            ("Refund order ORD1001 because damaged", "action"),
            ("帮我退款 ORD1001", "action"),
            ("Track my package ORD1002", "action"),
            # Advice about a write asks for an answer, not for the write.
            ("should I return it because damaged", "informational"),
            ("is it possible to return it", "informational"),
            ("Should I return order ORD1001?", "informational"),
            ("shall I cancel order ORD1001", "informational"),
            ("do I need to return it", "informational"),
            ("must I return it before getting a refund", "informational"),
            ("我该退货吗", "informational"),
            ("我应该退货 ORD1001 吗", "informational"),
            ("需要退货吗", "informational"),
            ("有必要退款吗", "informational"),
            ("我们应该退货吗", "informational"),
            ("是不是该退货", "informational"),
            ("是不是应该退货 ORD1001", "informational"),
            ("应该退款 ORD1001？", "informational"),
            # A request phrased as a question, an instruction, and advice
            # about a read keep their meaning.
            ("Can I get a refund for order ORD1001?", "action"),
            ("Can you refund order ORD1001?", "action"),
            ("You should refund order ORD1001", "action"),
            ("I need to return it", "action"),
            ("should I track order ORD1001", "action"),
            ("可以退货吗", "action"),
            ("你应该退款 ORD1001", "action"),
            ("你们应该退款 ORD1001", "action"),
            ("is it possible to get a refund for order ORD1001", "action"),
            # 该/应该 asks for advice only as a question. Without 吗 it tells
            # the assistant what to do, like "you should".
            ("应该退款 ORD1001，原因是损坏", "action"),
            ("这个订单应该退款，原因是损坏", "action"),
            ("有必要退货 ORD1001", "action"),
            # A particle may follow a reason clause, and 呢, 对吧 or a final 不
            # ask as well.
            ("应该退货 ORD1001，原因是尺寸不合适，对吗", "informational"),
            ("有必要退货 ORD1001，原因是尺寸不合适，对吗", "informational"),
            ("我应该退货 ORD1001，因为尺寸不合适，对吧", "informational"),
            ("应当退货 ORD1001，原因是尺寸不合适，对吗", "informational"),
            ("应该退货 ORD1001，原因是尺寸不合适吗", "informational"),
            ("应该退货 ORD1001，原因是尺寸不合适，可以吗", "informational"),
            ("应该退货 ORD1001 呢", "informational"),
            ("有必要退货 ORD1001 呢", "informational"),
            ("我应该退货 ORD1001 不", "informational"),
            ("应该退货 ORD1001 对吧", "informational"),
            # 是否, 是不是, 有没有 and 应不应该 ask without a particle.
            ("是否应该退货 ORD1001", "informational"),
            ("是否该退货 ORD1001", "informational"),
            ("是否应该退款 ORD1001", "informational"),
            ("是否有必要退货 ORD1001", "informational"),
            ("有没有必要退货 ORD1001", "informational"),
            ("是不是有必要退货 ORD1001", "informational"),
            ("我应不应该退货 ORD1001", "informational"),
            # An option question ("A 还是 B").
            ("我应该退货 ORD1001 还是换个尺寸", "informational"),
            ("我应该退货 ORD1001 还是换货", "informational"),
            ("该退货 ORD1001 还是该换货", "informational"),
            ("请问应该退货 ORD1001 还是退款", "informational"),
            ("应该退货 ORD1001 还是继续用", "informational"),
            ("我应该退货 ORD1001，尺寸不合适，还是换货", "informational"),
            ("是否应该退货 ORD1001，尺寸不合适", "informational"),
            # A question is a question whoever its subject is.
            ("你应该退货 ORD1001 吗", "informational"),
            ("你们是不是该退货 ORD1001", "informational"),
            # 是否, 是不是 and 有没有 ask also without a modal, and 请问
            # opens a question.
            ("是否退货 ORD1001", "informational"),
            ("我在考虑是否退货 ORD1001", "informational"),
            ("有没有退货 ORD1001", "informational"),
            ("是否要退货 ORD1001", "informational"),
            ("是不是要退货 ORD1001", "informational"),
            ("请问应该退货 ORD1001", "informational"),
            # A polite request keeps its particle: the assistant is to do
            # the write. A question may still ask the assistant something.
            ("应该退货 ORD1001，尺寸不合适，帮我退好吗", "action"),
            ("你应该退款 ORD1001，帮我处理一下可以吗", "action"),
            ("我应该退货 ORD1001 吗，麻烦告诉我", "informational"),
            ("应该退货 ORD1001 吗，帮我看看", "informational"),
            # A request phrased as a permission question stays a request.
            ("是不是可以帮我退货 ORD1001", "action"),
            ("是不是可以帮我退款 ORD1001", "action"),
            ("是否可以帮我退货 ORD1001", "action"),
            ("能不能退货 ORD1001", "action"),
            # A status question asks what was done, not what to do: the aspect
            # particle after a bare write makes it history.
            ("这个订单是不是退货了", "historical"),
            ("是不是退款了 ORD1001", "historical"),
            ("有没有退货过 ORD1001", "historical"),
            ("是不是在退货 ORD1001", "action"),
            # A completion question asks the same: whether the write has
            # arrived, succeeded or been received. It opened the write flow.
            ("退款到账了吗", "historical"),
            ("我的退款到了没", "historical"),
            ("退货签收了没有", "historical"),
            ("退款处理完了吗", "historical"),
            ("取消成功了吗", "historical"),
            ("换货到了吗", "historical"),
            ("退款还在审核中吗", "historical"),
            ("Has my refund for order ORD1001 been processed?", "historical"),
            ("Did you receive my return for order ORD1001?", "historical"),
            ("Has my refund arrived yet?", "historical"),
            ("Is my refund done yet?", "historical"),
            ("Where is my refund?", "historical"),
            # Behind a modal the particle changes nothing: the question still
            # asks whether to do the write.
            ("是不是该退货了 ORD1001", "informational"),
        ],
    )
    def test_classify_speech_act(self, text: str, expected: str) -> None:
        assert classify_speech_act(text) == expected


@pytest.mark.asyncio
async def test_detection_carries_speech_act() -> None:
    result = await RuleBasedIntentDetector().detect_multi(
        "I already returned order ORD1001 because damaged; what is your return policy?"
    )
    assert result.speech_act == "historical"
    acts = {item.query: item.speech_act for item in result.co_detected}
    assert acts.get("what is your return policy?") == "informational"


# ---------------------------------------------------------------------------
# Shared-target expansion (admission layer P2)
# ---------------------------------------------------------------------------


def test_find_order_ids_returns_every_instance_in_order() -> None:
    assert find_order_ids("Refund orders ORD1001 and ORD1002 because damaged") == [
        "ORD1001",
        "ORD1002",
    ]
    assert find_order_ids("ORD1001 和 ORD1002 都要退款") == ["ORD1001", "ORD1002"]
    assert find_order_ids("refund ORD1001") == ["ORD1001"]


def test_bare_quantity_after_order_word_is_not_an_order_entity() -> None:
    # "order 3 items" captures "3": a quantity must not expand the
    # request into a second confirmation-gated write frame.
    assert find_order_ids("order 3 items and refund ORD1001") == ["ORD1001"]
    assert find_order_ids("I want to return order 12") == []
    # Purely numeric ids stay valid when long enough to be ids, and the
    # explicit 订单号 marker keeps accepting any form.
    assert find_order_ids("订单 12345 怎么退款") == ["12345"]
    assert find_order_ids("订单号 3 的退款进度") == ["3"]


@pytest.mark.asyncio
async def test_shared_verb_two_orders_expand_to_two_frames() -> None:
    query = "Refund orders ORD1001 and ORD1002 because damaged"
    result = await RuleBasedIntentDetector().detect_multi(query)
    frames = [(result.primary.intent.value, result.entity_index)] + [
        (item.intent.value, item.entity_index) for item in result.co_detected
    ]
    assert frames == [("refund", 0), ("refund", 1)]


# ---------------------------------------------------------------------------
# LLM speech-act passthrough (admission layer P3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_historical_frame_anchored_in_blocked_clause() -> None:
    query = "I already returned order ORD1001 because damaged; what is your return policy?"
    content = json.dumps(
        {
            "primary": "return",
            "confidence": 0.9,
            "primary_query": "I already returned order ORD1001 because damaged",
            "speech_act": "historical",
            "co_detected": [
                {
                    "intent": "policy",
                    "confidence": 0.9,
                    "query": "what is your return policy?",
                    "speech_act": "informational",
                }
            ],
        }
    )
    result = await LLMIntentDetector(model(content)).detect_multi(query)
    assert result.primary.intent is Intent.RETURN
    assert result.speech_act == "historical"
    assert result.co_detected[0].speech_act == "informational"


@pytest.mark.asyncio
async def test_llm_action_frame_expands_shared_orders() -> None:
    query = "Refund orders ORD1001 and ORD1002 because damaged"
    content = json.dumps(
        {
            "primary": "refund",
            "confidence": 0.9,
            "primary_query": query,
            "co_detected": [],
        }
    )
    result = await LLMIntentDetector(model(content)).detect_multi(query)
    assert result.entity_index == 0
    assert [(item.intent.value, item.entity_index) for item in result.co_detected] == [
        ("refund", 1)
    ]


@pytest.mark.asyncio
async def test_llm_invalid_speech_act_rejects_whole_verdict() -> None:
    content = json.dumps(
        {
            "primary": "refund",
            "confidence": 0.9,
            "primary_query": "refund order A",
            "speech_act": "wishful-thinking",
            "co_detected": [],
        }
    )
    result = await LLMIntentDetector(model(content)).detect_multi("refund order A")
    assert result.primary.intent is Intent.UNKNOWN
    assert (result.primary.metadata or {}).get("invalid_response") is True


@pytest.mark.parametrize(
    "query,expected",
    [
        ("退款是什么意思", "informational"),
        ("解释一下退货的含义", "informational"),
        ("取消是什么含义", "informational"),
        ("The email mentions a return for ORD1001", "informational"),
        ("客服说订单 ORD1001 可以退款", "informational"),
        ("Refund order ORD1001 that I bought last week", "action"),
        ("Please return the item I received yesterday", "action"),
        ("Refund ORD1001; I already have the receipt", "action"),
        ("我上周买的订单 ORD1001，请退款", "action"),
        ("我已经收到货了，请退款 ORD1001", "action"),
        ("If ORD1001 has already shipped, refund it", "conditional"),
        ("如果订单已经发货，请退款 ORD1001", "conditional"),
        ("I tracked order ORD1001 last week", "historical"),
        ("I already checked order ORD1001", "historical"),
        ("我上周查过物流，还没到", "historical"),
    ],
)
def test_admission_speech_act_depends_on_request_not_incidental_time(
    query: str, expected: str
) -> None:
    assert classify_speech_act(query) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "退款是什么意思",
        "退货的含义是什么",
        "The email mentions a return for ORD1001; I never asked for it",
        "The agent suggested a refund for ORD1001",
    ],
)
async def test_definitions_and_unquoted_reports_never_become_current_writes(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    frames = [(result.primary.intent, result.speech_act)] + [
        (item.intent, item.speech_act) for item in result.co_detected
    ]
    assert all(
        act != "action"
        for intent, act in frames
        if intent in {Intent.REFUND, Intent.RETURN, Intent.CANCEL}
    )
    assert result.speech_act == "informational"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Do not refund order ORD1001; just track it",
        "Do not refund order ORD1001; track orders ORD1002 and ORD1003",
        "Track orders ORD1001 and ORD1002",
        "Track packages ORD1001 and ORD1002",
        "Track my parcels ORD1001 and ORD1002",
        "Check orders ORD1001 and ORD1002",
    ],
)
async def test_tracking_and_order_plurals_keep_read_tasks(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    expected = Intent.QUERY_ORDER if query.startswith("Check") else Intent.TRACK_SHIPPING
    count = 1 if query.endswith("track it") else 2
    assert [intent for intent, _ in requests(result, query)] == [expected] * count
    assert [result.entity_index, *(item.entity_index for item in result.co_detected)] == list(
        range(count)
    )
    assert result.speech_act == "action"


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", ["policy", "faq", "complaint", "handoff", "cancel"])
async def test_shared_entities_expand_only_order_bound_tasks(intent: str) -> None:
    query = {
        "policy": "Return policy for ORD1001 and ORD1002",
        "faq": "What do ORD1001 and ORD1002 mean?",
        "complaint": "File a complaint about ORD1001 and ORD1002",
        "handoff": "Connect me to a human about ORD1001 and ORD1002",
        "cancel": "Cancel ORD1001 and ORD1002",
    }[intent]
    rule = await RuleBasedIntentDetector().detect_multi(query)
    llm = await LLMIntentDetector(model(verdict(intent, query))).detect_multi(query)
    assert rule.co_detected == []
    assert llm.co_detected == []
    assert llm.primary.intent.value == intent


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "query,span",
    [
        ("I already returned order ORD1001", "returned order ORD1001"),
        ("I refunded order ORD1001 last week", "refunded order ORD1001"),
        ("I already checked order ORD1001", "checked order ORD1001"),
        ("If ORD1001 has already shipped, refund it", "refund it"),
        ("If a refund is possible, refund ORD1001", "refund ORD1001"),
        ("如果可以退款，请退款 ORD1001", "退款 ORD1001"),
        ("The email mentions a return for ORD1001", "return for ORD1001"),
        ("退款是什么意思", "退款"),
    ],
)
async def test_model_action_cannot_escape_nonaction_owner_clause(
    query: str, span: str, explicit: bool
) -> None:
    data = json.loads(verdict("query_order" if "checked" in span else "refund", span))
    if explicit:
        data["speech_act"] = "action"
    result = await LLMIntentDetector(model(json.dumps(data))).detect_multi(query)
    # Legacy labels may safely inherit the non-action classification. An
    # explicitly declared action must never override the source evidence.
    assert result.primary.intent is Intent.UNKNOWN or result.speech_act != "action"


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["primary", "secondary", "unknown"])
@pytest.mark.parametrize("bad_label", [None, [], {}, ["action"], 1, True, "execute"])
async def test_all_malformed_speech_act_labels_fail_closed(field: str, bad_label: Any) -> None:
    query = "Refund order A; return my shoes"
    data = json.loads(
        verdict(
            "unknown" if field == "unknown" else "refund",
            "" if field == "unknown" else "Refund order A",
            []
            if field == "unknown"
            else [{"intent": "return", "confidence": 0.8, "query": "return my shoes"}],
        )
    )
    if field == "unknown":
        data["confidence"] = 0
    if field == "secondary":
        data["co_detected"][0]["speech_act"] = bad_label
    else:
        data["speech_act"] = bad_label
    result = await LLMIntentDetector(model(json.dumps(data))).detect_multi(query)
    assert result.primary.intent is Intent.UNKNOWN
    assert (result.primary.metadata or {}).get("invalid_response") is True
    assert not result.co_detected


def test_llm_prompt_has_one_model_frame_per_shared_span() -> None:
    prompt = LLMIntentDetector(model(""))._build_multi_intent_system_prompt()
    assert "one entry per order" not in prompt
    assert "one entry for the entire shared span" in prompt
    assert "parser" in prompt and "expands" in prompt


@pytest.mark.asyncio
async def test_model_duplicate_shared_span_is_rejected_not_expanded_twice() -> None:
    query = "Refund orders ORD1001 and ORD1002 because damaged"
    content = verdict("refund", query, [{"intent": "refund", "confidence": 0.8, "query": query}])
    result = await LLMIntentDetector(model(content)).detect_multi(query)
    assert result.primary.intent is Intent.UNKNOWN
    assert not result.co_detected


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
async def test_optional_speech_act_compatibility_preserves_conditional_history_and_shared_reads(
    explicit: bool,
) -> None:
    spans = [
        ("refund", "If ORD1001 has already shipped, refund it", "conditional"),
        ("track_shipping", "I tracked ORD1002 last week", "historical"),
        ("track_shipping", "Track orders ORD1003 and ORD1004", "action"),
    ]
    data = json.loads(
        verdict(
            spans[0][0],
            spans[0][1],
            [{"intent": intent, "query": span, "confidence": 0.8} for intent, span, _ in spans[1:]],
        )
    )
    if explicit:
        data["speech_act"] = spans[0][2]
        for item, (_, _, act) in zip(data["co_detected"], spans[1:], strict=True):
            item["speech_act"] = act
    query = "; ".join(span for _, span, _ in spans)
    result = await LLMIntentDetector(model(json.dumps(data))).detect_multi(query)
    assert result.speech_act == "conditional"
    assert [(item.speech_act, item.entity_index) for item in result.co_detected] == [
        ("historical", 0),
        ("action", 0),
        ("action", 1),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "如果符合条件，请退款 ORD1001",
        "If a refund is possible, refund ORD1001",
        "如果订单已经发货，请退款 ORD1001",
    ],
)
async def test_rule_condition_owns_consequent_and_retains_conditional_marker(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.REFUND
    assert result.speech_act == "conditional"
    assert (result.primary_query or query) == query
    assert not result.co_detected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("Refund ORD1001 that I bought last week", "action"),
        ("Refund my already returned item ORD1001", "action"),
        ("If ORD1001 was already returned, refund it", "conditional"),
        ("I received a refund for ORD1001 last week", "historical"),
        ("My return for ORD1001 was processed yesterday", "historical"),
        ("I asked for a refund for ORD1001 last week", "historical"),
    ],
)
async def test_task_history_and_current_request_chronology_in_both_detectors(
    query: str, expected: str
) -> None:
    assert classify_speech_act(query) == expected
    rule = await RuleBasedIntentDetector().detect_multi(query)
    assert rule.speech_act == expected
    llm = await LLMIntentDetector(model(verdict("refund", query))).detect_multi(query)
    assert llm.primary.intent is Intent.REFUND
    assert llm.speech_act == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", ["refund", "return", "query_order", "track_shipping"])
async def test_llm_whole_input_shared_expansion_keeps_secondary_source_evidence(
    intent: str,
) -> None:
    query = {
        "refund": "Refund orders ORD1001 and ORD1002",
        "return": "Return orders ORD1001 and ORD1002",
        "query_order": "Check orders ORD1001 and ORD1002",
        "track_shipping": "Track orders ORD1001 and ORD1002",
    }[intent]
    result = await LLMIntentDetector(model(verdict(intent, ""))).detect_multi(query)
    assert result.primary.intent.value == intent
    assert len(result.co_detected) == 1
    assert result.co_detected[0].query == query
    assert result.co_detected[0].entity_index == 1


@pytest.mark.parametrize(
    "query",
    [
        "I want a refund for the item I already returned",
        "I need a refund for ORD1001 that I returned last week",
    ],
)
def test_current_noun_form_request_is_not_history(query: str) -> None:
    assert classify_speech_act(query) == "action"


# ── A reason stated with the request ──


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected", "reason"),
    [
        ("退货 ORD1001，原因是颜色不对", Intent.RETURN, "颜色不对"),
        ("退货 ORD1001，原因是不想要了", Intent.RETURN, "不想要了"),
        ("退货 ORD1001，因为不喜欢", Intent.RETURN, "不喜欢"),
        ("退款 ORD1001，因为不需要了", Intent.REFUND, "不需要了"),
        # A colon without a space opens the reason for the slot extractor too.
        ("Return order ORD1001, reason:I do not like it", Intent.RETURN, "I do not like it"),
        # Two markers: the extractor takes the "because" clause; every reason clause
        # is hidden.
        (
            "For some reason the box is open, return order ORD1001 because I do not like it",
            Intent.RETURN,
            "I do not like it",
        ),
        # A negator stands before the reason; it denies nothing of the request.
        (
            "There is no reason to wait, refund order ORD1001 because it is broken",
            Intent.REFUND,
            "it is broken",
        ),
        (
            "Not because I changed my mind, refund order ORD1001",
            Intent.REFUND,
            "I changed my mind",
        ),
        (
            "Return order ORD1001, the reason is I do not like it",
            Intent.RETURN,
            "I do not like it",
        ),
        ("Return order ORD1001 because I don't like it", Intent.RETURN, "I don't like it"),
        (
            "Return order ORD1001 because I no longer need it",
            Intent.RETURN,
            "I no longer need it",
        ),
        ("Refund order ORD1001 because I don't need it", Intent.REFUND, "I don't need it"),
    ],
)
async def test_reason_stated_with_the_request_keeps_it(
    query: str, expected: Intent, reason: str
) -> None:
    from app.services.slot_filling.slot_types import extract_slots_from_message

    # A negation or correction cue inside the reason ("不对", "do not")
    # blocked the whole turn or cut it: nothing was staged and nothing asked.
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is expected
    # An empty primary query stands for the whole message.
    assert result.primary_query in {"", query}
    assert result.co_detected == []
    assert extract_slots_from_message(expected.value, query, {}) == {
        "order_id": "ORD1001",
        "reason": reason,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        # The refusal stands before the reason.
        "不退款 ORD1001，原因是颜色不对",
        "我不打算退货 ORD1001，因为不想要了",
        "I no longer want a refund for order ORD1001 because I do not like it",
        # A reason that runs into a refused write hides nothing: the write keeps
        # its negator.
        "退货 ORD1001，因为不要退款了",
        "退款 ORD1001，原因是尺寸不合适，不需要退货",
        "Refund order ORD1001 because I do not want to return it",
    ],
)
async def test_reason_clause_withholds_no_refusal(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent not in {Intent.REFUND, Intent.RETURN, Intent.CANCEL}
    assert result.co_detected == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        # A correction outside the reason still replaces the earlier request.
        "退款 ORD1001，原因是颜色不对。不对，我要退货 ORD1001",
        "Refund order ORD1001 because it is broken, actually return my shoes",
    ],
)
async def test_correction_outside_the_reason_still_replaces(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.RETURN
    assert result.co_detected == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cued", "twin"),
    [
        ("退货 ORD1001，原因是颜色不对", "退货 ORD1001，原因是质量问题"),
        ("退款 ORD1001，因为颜色不对", "退款 ORD1001，因为坏了"),
        ("退货 ORD1001，因为不喜欢", "退货 ORD1001，因为尺码偏小"),
        ("退款 ORD1001，因为不需要了", "退款 ORD1001，因为尺寸不合适"),
        (
            "退货 ORD1001，因为坏了，另外退款 ORD1002，原因是颜色不对",
            "退货 ORD1001，因为坏了，另外退款 ORD1002，原因是质量问题",
        ),
        (
            "退货 ORD1001，原因是颜色不对，不想要了",
            "退货 ORD1001，原因是尺寸不合适，尺码偏小",
        ),
        (
            "Return order ORD1001 because I no longer need it",
            "Return order ORD1001 because it is the wrong size",
        ),
        (
            "Refund order ORD1001 because I don't need it",
            "Refund order ORD1001 because it is the wrong size",
        ),
        (
            "Since I do not need it, refund order ORD1001",
            "Since it is the wrong size, refund order ORD1001",
        ),
    ],
)
async def test_cue_inside_the_reason_reads_like_a_neutral_reason(cued: str, twin: str) -> None:
    from app.services.intent.multi_intent import request_spans

    # The requests of the message are the ones of the same message with a
    # neutral reason: same intent, same speech act, same number of requests.
    detector = RuleBasedIntentDetector()
    left, right = await detector.detect_multi(cued), await detector.detect_multi(twin)
    assert left.primary.intent is right.primary.intent
    assert left.speech_act == right.speech_act
    assert bool(left.primary_query) == bool(right.primary_query)
    assert [(item.intent, item.speech_act) for item in left.co_detected] == [
        (item.intent, item.speech_act) for item in right.co_detected
    ]
    assert len(request_spans(cued)) == len(request_spans(twin))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        # The slot extractor reads no reason after this marker, so nothing is hidden.
        "The reason was I do not like it, so return order ORD1001",
        # A deferral inside the reason belongs to the request.
        "退货 ORD1001，原因是损坏，明天再退",
        "Return order ORD1001 because I never got the right size, maybe later",
    ],
)
async def test_reason_that_carries_a_cue_of_its_own_hides_nothing(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.UNKNOWN
    assert result.co_detected == []


@pytest.mark.asyncio
async def test_change_of_mind_stated_as_the_reason_still_replaces() -> None:
    # The reason names another request ("改为退货"): it is no plain reason, and
    # the correction still holds.
    result = await RuleBasedIntentDetector().detect_multi("退款 ORD1001，原因是想改为退货")
    assert result.primary.intent is Intent.RETURN and result.co_detected == []


# ── A negator in another clause ──


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "No, refund order ORD1001",
        'It is not "because I changed my mind", refund order ORD1001',
        "No, if possible, refund order ORD1001",
    ],
)
async def test_negator_in_another_clause_withholds_nothing(query: str) -> None:
    from app.services.slot_filling.slot_types import extract_slots_from_message

    # The clauses were joined with a space, which read "no refund".
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent is Intent.REFUND and result.co_detected == []
    assert extract_slots_from_message("refund", query, {})["order_id"] == "ORD1001"


def test_softener_clause_is_hidden_where_it_stands() -> None:
    from app.services.intent.multi_intent import _blank_softeners

    # Offsets are preserved: the reason mask of the same pass relies on them.
    text = "No, if possible, refund order ORD1001"
    assert _blank_softeners(text) == "No," + " " * 12 + ", refund order ORD1001"
    assert len(_blank_softeners(text)) == len(text)


# ── Orders named outside the request's own clause ──


@pytest.mark.parametrize(
    ("query", "targets"),
    [
        # An order in the stated reason is context, not a second target.
        ("退货 ORD1001，原因是 ORD1002 发错货了", ["ORD1001"]),
        ("退款 ORD1001，因为 ORD1002 发错货了", ["ORD1001"]),
        ("Return order ORD1001 because order ORD1002 was wrong", ["ORD1001"]),
        ("退货 ORD1001 和 ORD1002，原因是 ORD1003 发错货了", ["ORD1001", "ORD1002"]),
        (
            "退货 ORD1001，原因是 ORD1002 发错货了而且包装也坏了看着像被人拆过，ORD1003 也退",
            ["ORD1001", "ORD1003"],
        ),
        # A cancel glued to the end is dialogue control, not a target.
        ("退货 ORD1001，取消 ORD1002", ["ORD1001"]),
        ("退货 ORD1001，再取消 ORD1002", ["ORD1001"]),
        ("退货 ORD1001 再取消 ORD1002", ["ORD1001"]),
        ("退货 ORD1001，原因是损坏，取消 ORD1002", ["ORD1001"]),
        ("Return order ORD1001 then cancel order ORD1002", ["ORD1001"]),
        # The orders of the request itself.
        ("退款 ORD1001 和 ORD1002", ["ORD1001", "ORD1002"]),
        ("退款 ORD1001，ORD1002 也退", ["ORD1001", "ORD1002"]),
        ("Refund orders ORD1001 and ORD1002 because damaged", ["ORD1001", "ORD1002"]),
        ("退货 ORD1001，原因是损坏", ["ORD1001"]),
        # The request names no order of its own: the orders of its text
        # are what it is about.
        ("The reason is ORD1002 is damaged, return it", ["ORD1002"]),
        ("因为 ORD1001 和 ORD1002 坏了我想退货", ["ORD1001", "ORD1002"]),
        ("Because ORD1001 and ORD1002 are broken I want to return them", ["ORD1001", "ORD1002"]),
    ],
)
def test_request_targets_are_the_orders_of_the_request_alone(
    query: str, targets: list[str]
) -> None:
    from app.services.intent.multi_intent import target_order_ids

    assert target_order_ids(query) == targets


@pytest.mark.parametrize(
    ("query", "count"),
    [
        ("退货 ORD1001，原因是 ORD1002 发错货了", 1),
        ("退货 ORD1001 和 ORD1002，原因是 ORD1003 发错货了", 2),
        ("退货 ORD1001，原因是 ORD1002 发错货了而且包装也坏了看着像被人拆过，ORD1003 也退", 2),
        ("退货 ORD1001，取消 ORD1002", 1),
        ("Return order ORD1001 then cancel order ORD1002", 1),
        ("The reason is ORD1002 is damaged, return it", 1),
        ("因为 ORD1001 和 ORD1002 坏了我想退货", 2),
        ("Because ORD1001 and ORD1002 are broken I want to return them", 2),
        ("退款 ORD1001 和 ORD1002", 2),
    ],
)
def test_frames_expand_over_the_request_targets_alone(query: str, count: int) -> None:
    from app.services.intent.multi_intent import shared_target_count

    assert shared_target_count(Intent.RETURN, query, "action") == count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "frames"),
    [
        ("退货 ORD1001，原因是 ORD1002 发错货了", [("return", 0)]),
        ("退款 ORD1001，因为 ORD1002 发错货了", [("refund", 0)]),
        ("退货 ORD1001 和 ORD1002，原因是 ORD1003 发错货了", [("return", 0), ("return", 1)]),
        (
            "退货 ORD1001，原因是 ORD1002 发错货了而且包装也坏了看着像被人拆过，ORD1003 也退",
            [("return", 0), ("return", 1)],
        ),
        ("退货 ORD1001 再取消 ORD1002", [("return", 0)]),
        ("退款 ORD1001 和 ORD1002", [("refund", 0), ("refund", 1)]),
        ("因为 ORD1001 和 ORD1002 坏了我想退货", [("return", 0), ("return", 1)]),
    ],
)
async def test_orders_outside_the_request_open_no_frame(
    query: str, frames: list[tuple[str, int]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    found = [(result.primary.intent.value, result.entity_index)]
    found += [(item.intent.value, item.entity_index) for item in result.co_detected]
    assert found == frames


# ── A stated reason that leads in to its request ──


@pytest.mark.parametrize(
    ("query", "clause"),
    [
        ("因为 ORD1002 发错货了所以退款 ORD1001", "退款 ORD1001"),
        ("因为 ORD1002 发错货了，所以我想退货 ORD1001", "所以我想退货 ORD1001"),
        # A lookup opens the request as well.
        ("因为 ORD1002 发错货了所以查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        ("因为 ORD1002 还没到货所以我想查 ORD1001", "查 ORD1001"),
        ("因为 ORD1002 发错货了，ORD1001 我要退货", "ORD1001 我要退货"),
        ("因为 ORD1002 发错货了所以 ORD1001 我要退货", "ORD1001 我要退货"),
        ("因为 ORD1001 和 ORD1002 坏了我想退货", "我想退货"),
        ("因为尺寸不合适所以退款 ORD1001", "退款 ORD1001"),
        (
            "Because order ORD1002 was wrong I want to refund order ORD1001",
            "refund order ORD1001",
        ),
        (
            "Because the refund for ORD1002 is stuck I want to return order ORD1001",
            "return order ORD1001",
        ),
        ("Since ORD1002 arrived broken I need to return ORD1001", "return ORD1001"),
        # No stated reason in front: the text is the request.
        ("退款 ORD1001，原因是 ORD1002 发错货了", "退款 ORD1001，原因是 ORD1002 发错货了"),
        (
            "Return order ORD1001 because order ORD1002 was wrong",
            "Return order ORD1001 because order ORD1002 was wrong",
        ),
        # A stated reason alone names no request.
        ("因为 ORD1002 发错货了", "因为 ORD1002 发错货了"),
    ],
)
def test_request_starts_after_a_stated_reason(query: str, clause: str) -> None:
    from app.services.intent.multi_intent import request_clause

    assert request_clause(query) == clause


@pytest.mark.parametrize(
    ("query", "targets"),
    [
        # The order of the reason is no target of the request.
        ("因为 ORD1002 发错货了所以退款 ORD1001", ["ORD1001"]),
        ("因为 ORD1002 发错货了，ORD1001 我要退货", ["ORD1001"]),
        ("因为 ORD1002 发错货了所以 ORD1001 我要退货", ["ORD1001"]),
        ("因为 ORD1002 发错货了所以查一下 ORD1001 到哪了", ["ORD1001"]),
        ("因为 ORD1002 还没到货所以我想查 ORD1001", ["ORD1001"]),
        ("Because order ORD1002 was wrong I want to refund order ORD1001", ["ORD1001"]),
        ("Because the refund for ORD1002 is stuck I want to return order ORD1001", ["ORD1001"]),
        # The request names no order of its own: the orders of its text
        # are what it is about.
        ("因为 ORD1002 发错货了所以我想退货", ["ORD1002"]),
        ("因为 ORD1001 和 ORD1002 坏了我想退货", ["ORD1001", "ORD1002"]),
    ],
)
def test_leading_reason_names_no_target(query: str, targets: list[str]) -> None:
    from app.services.intent.multi_intent import target_order_ids

    assert target_order_ids(query) == targets


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "frames"),
    [
        ("因为 ORD1002 发错货了所以退款 ORD1001", [("refund", 0)]),
        ("因为 ORD1002 发错货了，所以我想退货 ORD1001", [("return", 0)]),
        ("因为 ORD1002 发错货了，ORD1001 我要退货", [("return", 0)]),
        # The label is the request's: a noun of the reason labels nothing.
        ("因为 ORD1002 的退款一直不到账我想退货 ORD1001", [("return", 0)]),
        # A lookup is the request's too: it reads the order the request names.
        ("因为 ORD1002 发错货了所以查一下 ORD1001 到哪了", [("track_shipping", 0)]),
        ("因为 ORD1002 还没到货所以我想查 ORD1001", [("query_order", 0)]),
        ("因为 ORD1001 和 ORD1002 坏了我想退货", [("return", 0), ("return", 1)]),
        ("Because order ORD1002 was wrong I want to refund order ORD1001", [("refund", 0)]),
        ("Because the refund for ORD1002 is stuck I want to return order ORD1001", [("return", 0)]),
        ("Since ORD1002 arrived broken I need to return ORD1001", [("return", 0)]),
    ],
)
async def test_leading_reason_opens_no_frame_of_its_own(
    query: str, frames: list[tuple[str, int]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    found = [(result.primary.intent.value, result.entity_index)]
    found += [(item.intent.value, item.entity_index) for item in result.co_detected]
    assert found == frames


# ── A stated reason alone states no request ──


@pytest.mark.parametrize(
    ("query", "stated"),
    [
        # The write word names what went wrong.
        ("因为 ORD1002 的退款被拒绝了", False),
        ("因为申请退款被拒绝了", False),
        ("因为退款一直不到账", False),
        ("因为申请退款 ORD1002 被拒绝了", False),
        ("因为退款失败了", False),
        ("因为 ORD1002 退款失败了", False),
        ("因为 ORD1002 的退款还没到账", False),
        ("因为退货还没退款", False),
        ("因为申请退货被拒绝了", False),
        ("因为 ORD1002 退货被拒绝了", False),
        ("因为取消失败", False),
        ("因为 ORD1002 取消不了", False),
        ("因为退货 ORD1002 被拒绝了", False),
        ("因为退款 ORD1002 没成功", False),
        ("因为还没退款", False),
        ("Because my refund was rejected", False),
        ("Because the refund for ORD1002 was rejected", False),
        ("Because order ORD1002 was wrong", False),
        ("Because my refund for ORD1002 still has not arrived", False),
        ("Because the refund of ORD1002 failed", False),
        ("Because my return of ORD1002 was rejected", False),
        ("Because they refused to refund ORD1002", False),
        ("Because my refund ORD1002 was declined", False),
        ("Because the refund for ORD1002 is stuck", False),
        # No request cue follows the reason.
        ("因为 ORD1002 发错货了", False),
        ("因为尺寸不合适", False),
        # The request is a clause of its own.
        ("因为 ORD1002 发错货了，退款 ORD1001", True),
        ("因为 ORD1002 发错货了。我要退货", True),
        ("因为 ORD1002 的退款被拒绝了，我想退货", True),
        ("因为退款被拒绝了，投诉", True),
        ("Because order ORD1002 was wrong, refund order ORD1001", True),
        ("Because the refund for ORD1002 was rejected, I want to return it", True),
        # A volitional opener.
        ("因为 ORD1002 发错货了所以我想退货", True),
        ("Because it is the wrong size I want to return it", True),
        ("Because it arrived broken can you refund it", True),
        ("Because it arrived broken please refund order ORD1001", True),
        # The cue with its order right after it.
        ("因为 ORD1002 发错货了所以退款 ORD1001", True),
        ("因为 ORD1002 还没到货所以我想查 ORD1001", True),
        ("Because it arrived broken refund order ORD1001", True),
        # An order right in front of its cue.
        ("因为 ORD1002 发错货了所以 ORD1001 我要退货", True),
        # A lookup.
        ("因为 ORD1002 发错货了所以查一下 ORD1001 到哪了", True),
        ("因为 ORD1002 到货了所以查一下", True),
        ("因为 ORD1002 到货了所以查一下到哪了", True),
        # A bare write verb that ends the text.
        ("因为 ORD1002 发错货了想退货", True),
        ("因为尺寸不合适所以退款", True),
        ("因为尺寸不合适所以退", True),
        ("因为 ORD1002 坏了所以换货", True),
        ("因为 ORD1002 坏了所以想换货", True),
        ("因为 ORD1002 发错货了所以取消", True),
        ("因为不需要了所以取消 ORD1001", True),
        ("Because it arrived broken return it", True),
        ("Because it arrived broken track it", True),
        ("Because it arrived broken could I get a refund", True),
        # No stated reason in front: the text is the request.
        ("退款 ORD1001", True),
        ("ORD1001 到货了", True),
    ],
)
def test_stated_reason_alone_states_no_request(query: str, stated: bool) -> None:
    from app.services.intent.multi_intent import states_request_after_reason

    assert states_request_after_reason(query) is stated


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "因为 ORD1002 的退款被拒绝了",
        "因为申请退款被拒绝了",
        "因为退款一直不到账",
        "因为申请退款 ORD1002 被拒绝了",
        "因为退款失败了",
        "因为 ORD1002 退款失败了",
        "因为 ORD1002 的退款还没到账",
        "因为退货还没退款",
        "因为申请退货被拒绝了",
        "因为 ORD1002 退货被拒绝了",
        "因为取消失败",
        "因为 ORD1002 取消不了",
        "因为退货 ORD1002 被拒绝了",
        "因为退款 ORD1002 没成功",
        "因为还没退款",
        "因为 ORD1002 发错货了",
        "Because my refund was rejected",
        "Because the refund for ORD1002 was rejected",
        "Because order ORD1002 was wrong",
        "Because my refund for ORD1002 still has not arrived",
        "Because the refund of ORD1002 failed",
        "Because my return of ORD1002 was rejected",
        "Because they refused to refund ORD1002",
        "Because my refund ORD1002 was declined",
        "Because the refund for ORD1002 is stuck",
    ],
)
async def test_stated_reason_alone_opens_no_frame(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)

    assert result.primary.intent is Intent.UNKNOWN
    assert result.co_detected == []


# ── A stated reason stays with the request after it ──


@pytest.mark.parametrize(
    ("query", "spans"),
    [
        # The reason clause states no request: it stays with the request
        # after it, whatever separates the two.
        ("因为 ORD1002 发错货了，退款 ORD1001", ["因为 ORD1002 发错货了，退款 ORD1001"]),
        ("因为 ORD1002 发错货了。退款 ORD1001", ["因为 ORD1002 发错货了。退款 ORD1001"]),
        ("因为 ORD1002 发错货了；退款 ORD1001", ["因为 ORD1002 发错货了；退款 ORD1001"]),
        ("因为 ORD1002 发错货了！退款 ORD1001", ["因为 ORD1002 发错货了！退款 ORD1001"]),
        ("因为 ORD1002 发错货了\n退款 ORD1001", ["因为 ORD1002 发错货了\n退款 ORD1001"]),
        ("由于 ORD1002 发错货了，退款 ORD1001", ["由于 ORD1002 发错货了，退款 ORD1001"]),
        ("因为尺寸不合适。退货 ORD1001", ["因为尺寸不合适。退货 ORD1001"]),
        # The write word of the reason is a noun of a statement.
        (
            "因为 ORD1002 的退款被拒绝了，退货 ORD1001",
            ["因为 ORD1002 的退款被拒绝了，退货 ORD1001"],
        ),
        ("因为申请退款被拒绝了，退货 ORD1001", ["因为申请退款被拒绝了，退货 ORD1001"]),
        (
            "Because order ORD1002 was wrong, refund order ORD1001",
            ["Because order ORD1002 was wrong, refund order ORD1001"],
        ),
        (
            "Because order ORD1002 was wrong. Refund order ORD1001",
            ["Because order ORD1002 was wrong. Refund order ORD1001"],
        ),
        (
            "Because order ORD1002 was wrong, check order ORD1001",
            ["Because order ORD1002 was wrong, check order ORD1001"],
        ),
        (
            "Since it arrived broken. I want to return order ORD1001",
            ["Since it arrived broken. I want to return order ORD1001"],
        ),
        # What comes before the reason is a span of its own.
        (
            "我昨天买了 ORD1002。因为 ORD1003 发错货了，退款 ORD1001",
            ["我昨天买了 ORD1002。", "因为 ORD1003 发错货了，退款 ORD1001"],
        ),
        # A request of its own after the first is a span of its own.
        (
            "因为 ORD1002 发错货了，退款 ORD1001，退货 ORD1003",
            ["因为 ORD1002 发错货了，退款 ORD1001", "退货 ORD1003"],
        ),
        (
            "因为 ORD1002 发错货了。退款 ORD1001。退货 ORD1003",
            ["因为 ORD1002 发错货了。退款 ORD1001。", "退货 ORD1003"],
        ),
        (
            "因为 ORD1002 发错货了，退款 ORD1003，查一下 ORD1004",
            ["因为 ORD1002 发错货了，退款 ORD1003", "查一下 ORD1004"],
        ),
        (
            "因为 ORD1002 发错货了。退货 ORD1003。因为尺寸不合适，退货 ORD1004",
            ["因为 ORD1002 发错货了。退货 ORD1003。", "因为尺寸不合适，退货 ORD1004"],
        ),
        # A joiner or a conjunction parts the two: the request after it is
        # a span of its own.
        (
            "因为 ORD1002 发错货了，另外查一下 ORD1001",
            ["因为 ORD1002 发错货了", "查一下 ORD1001"],
        ),
        (
            "因为 ORD1002 发错货了，顺便查一下 ORD1001",
            ["因为 ORD1002 发错货了", "查一下 ORD1001"],
        ),
        (
            "Because order ORD1002 was wrong and I want to refund order ORD1001",
            ["Because order ORD1002 was wrong", "I want to refund order ORD1001"],
        ),
        # The reason clause states a request of its own, no stated reason
        # opens the left side, or a refusal stands in it.
        (
            "因为 ORD1002 发错货了想退货。退款 ORD1001",
            ["因为 ORD1002 发错货了想退货。", "退款 ORD1001"],
        ),
        (
            "我昨天买了 ORD1002，因为 ORD1003 发错货了，退款 ORD1001",
            ["我昨天买了 ORD1002，因为 ORD1003 发错货了", "退款 ORD1001"],
        ),
        ("ORD1001 到货了，退款 ORD1002", ["ORD1001 到货了", "退款 ORD1002"]),
        ("因为不需要了，退款 ORD1001", ["因为不需要了", "退款 ORD1001"]),
        (
            "退款 ORD1001。因为 ORD1002 的退款被拒绝了",
            ["退款 ORD1001。", "因为 ORD1002 的退款被拒绝了"],
        ),
    ],
)
def test_stated_reason_stays_with_the_request(query: str, spans: list[str]) -> None:
    from app.services.intent.multi_intent import request_spans

    assert request_spans(query) == spans


@pytest.mark.parametrize(
    ("query", "clause"),
    [
        # A reason clause that states no request hands over to what follows.
        ("因为 ORD1002 发错货了，退款 ORD1001", "退款 ORD1001"),
        ("因为 ORD1002 发错货了。我要退货", "我要退货"),
        ("因为 ORD1002 的退款被拒绝了，我想退货", "我想退货"),
        ("Because order ORD1002 was wrong, refund order ORD1001", "refund order ORD1001"),
        ("Because order ORD1002 was wrong. Refund order ORD1001", "Refund order ORD1001"),
        (
            "Since it arrived broken. I want to return order ORD1001",
            "I want to return order ORD1001",
        ),
        ("因为 ORD1002 发错货了。可以的话退款 ORD1001", "可以的话退款 ORD1001"),
        # What follows states no task either.
        ("因为退款被拒绝了，投诉", "投诉"),
        ("因为 ORD1002 的退款被拒绝了，一直没到账", "一直没到账"),
        ("因为 ORD1002 发错货了。转人工", "转人工"),
        # A write word of the reason in front of an order and its cue is no
        # request.
        ("因为退款 ORD1002 被拒绝了所以 ORD1001 我要退货", "ORD1001 我要退货"),
        ("因为申请退款 ORD1002 被拒绝了所以 ORD1001 我要退货", "ORD1001 我要退货"),
    ],
)
def test_request_starts_after_a_reason_that_states_none(query: str, clause: str) -> None:
    from app.services.intent.multi_intent import request_clause

    assert request_clause(query) == clause


@pytest.mark.parametrize(
    ("query", "targets"),
    [
        ("因为 ORD1002 发错货了，退款 ORD1001", ["ORD1001"]),
        ("因为 ORD1002 的退款被拒绝了，退货 ORD1001", ["ORD1001"]),
        ("Because order ORD1002 was wrong, refund order ORD1001", ["ORD1001"]),
        ("因为退款 ORD1002 被拒绝了所以 ORD1001 我要退货", ["ORD1001"]),
        ("因为申请退款 ORD1002 被拒绝了所以 ORD1001 我要退货", ["ORD1001"]),
        ("因为 ORD1002 和 ORD1003 发错货了，退货 ORD1001", ["ORD1001"]),
        # The request names no order of its own: the orders of its text are
        # what it is about.
        ("因为 ORD1002 发错货了。我要退货", ["ORD1002"]),
    ],
)
def test_request_after_a_reason_names_its_own_orders(query: str, targets: list[str]) -> None:
    from app.services.intent.multi_intent import target_order_ids

    assert target_order_ids(query) == targets


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "frames"),
    [
        # The request is a clause of its own after the reason.
        ("因为 ORD1002 发错货了，退款 ORD1001", [("refund", 0)]),
        ("因为 ORD1002 发错货了。我要退货", [("return", 0)]),
        ("因为 ORD1002 的退款被拒绝了，退货 ORD1001", [("return", 0)]),
        ("Because order ORD1002 was wrong, refund order ORD1001", [("refund", 0)]),
        ("Because order ORD1002 was wrong, check order ORD1001", [("query_order", 0)]),
        ("因为 ORD1002 发错货了。查一下 ORD1001 到哪了。", [("track_shipping", 0)]),
        ("因为 ORD1002 发错货了，退款 ORD1001 和 ORD1003", [("refund", 0), ("refund", 1)]),
        ("因为 ORD1002 和 ORD1003 发错货了，退货 ORD1001", [("return", 0)]),
        # The label is the request's: a write word of the reason is a noun.
        ("因为退款被拒绝了，投诉", [("complaint", 0)]),
        ("因为退款一直不到账，退款 ORD1001", [("refund", 0)]),
        # A write word of the reason in front of an order and its cue opens
        # no write.
        ("因为退款 ORD1002 被拒绝了所以 ORD1001 我要退货", [("return", 0)]),
        ("因为申请退款 ORD1002 被拒绝了所以 ORD1001 我要退货", [("return", 0)]),
    ],
)
async def test_request_after_a_reason_opens_its_own_frame(
    query: str, frames: list[tuple[str, int]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    found = [(result.primary.intent.value, result.entity_index)]
    found += [(item.intent.value, item.entity_index) for item in result.co_detected]
    assert found == frames


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        # What follows the reason states no task: a statement is no request.
        "因为 ORD1002 的退款被拒绝了，一直没到账",
        "因为 ORD1002 到货了，我很开心",
    ],
)
async def test_statement_after_a_reason_opens_no_frame(query: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)

    assert result.primary.intent is Intent.UNKNOWN
    assert result.co_detected == []


@pytest.mark.parametrize(
    ("query", "clause"),
    [
        ("退款 ORD1002，原因是损坏，我不用了", "我不用了"),
        ("退款 ORD1002，原因是买多了，那算了", "那算了"),
        ("Refund order ORD1002 because damaged, never mind", "never mind"),
    ],
)
def test_reason_mask_keeps_a_trailing_decline_clause_hidden(query: str, clause: str) -> None:
    from app.services.intent.multi_intent import mask_reason_clauses

    masked = mask_reason_clauses(query)

    # Shown to the request detectors, the clause reads as a refusal of the
    # request itself; the stored reason of the request ends before it.
    assert clause not in masked
    assert "ORD1002" in masked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "intent"),
    [
        ("退款 ORD1002，原因是损坏，我不用了", "refund"),
        ("退货 ORD1002，原因是尺寸不合适，不要了", "return"),
        ("退款 ORD1002，原因是买多了，那算了", "refund"),
        ("Refund order ORD1002 because damaged, never mind", "refund"),
    ],
)
async def test_request_with_a_trailing_decline_clause_is_read_as_detected(
    query: str, intent: str
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)

    assert result.primary.intent.value == intent
    assert result.co_detected == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # The word opens the question after it.
        ("请问，怎么退货", ["请问，怎么退货"]),
        ("请问一下，怎么退货", ["请问一下，怎么退货"]),
        ("请问下，退款要多久", ["请问下，退款要多久"]),
        ("麻烦请问一下，怎么退货", ["麻烦请问一下，怎么退货"]),
        ("请教一下，怎么退货", ["请教一下，怎么退货"]),
        ("我想问一下，怎么退货", ["我想问一下，怎么退货"]),
        ("我想问下，退款要多久", ["我想问下，退款要多久"]),
        # What opens the turn before the word states nothing of its own.
        ("好的，请问，退款要多久", ["好的，请问，退款要多久"]),
        ("嗯，请问，尺寸不合适", ["嗯，请问，尺寸不合适"]),
        ("不好意思，请问，怎么退货", ["不好意思，请问，怎么退货"]),
        ("ORD1002 到了，请问，退款要多久", ["ORD1002 到了，请问，退款要多久"]),
        ("如果 ORD1002 坏了，请问，退款", ["如果 ORD1002 坏了，请问，退款"]),
        # The word opens a request.
        ("请问，退款 ORD1002", ["请问，退款 ORD1002"]),
        ("我想问一下，退货 ORD1002", ["我想问一下，退货 ORD1002"]),
        ("请问，查一下 ORD1002", ["请问，查一下 ORD1002"]),
        ("ORD1001 坏了，请问，退款", ["ORD1001 坏了，请问，退款"]),
        # A request stands beside the question.
        ("请问，怎么退货，退款 ORD1002", ["请问，怎么退货", "退款 ORD1002"]),
        ("ORD1001 到了，请问，退款 ORD1002", ["ORD1001 到了，请问", "退款 ORD1002"]),
        # Glued to other words, the word is no clause of its own.
        ("请问退款 ORD1002", ["请问退款 ORD1002"]),
        ("请问退款，怎么退货", ["请问退款", "怎么退货"]),
        # A word outside the closed list is a clause as it was.
        ("请，怎么退货", ["请", "怎么退货"]),
        ("请问啊，怎么退货", ["请问啊", "怎么退货"]),
        # A word that closes a question is a clause of its own.
        ("怎么退货，请问", ["怎么退货", "请问"]),
    ],
)
def test_a_clause_that_is_only_a_way_of_asking_opens_what_follows_it(
    query: str, expected: list[str]
) -> None:
    # Read alone, the cue in the word ("请" in "请问", "我想" in "我想问一下")
    # made it a request of its own, and the question after it was cut off
    # from the word.
    assert request_spans(query) == expected


@pytest.mark.parametrize("word", WAYS_OF_ASKING)
def test_every_way_of_asking_opens_what_follows_it(word: str) -> None:
    opened = [f"{word}，怎么退货"]
    behind = [f"好的，{word}，退款要多久"]
    if word == "顺便问一下":
        # "顺便" is a joiner of requests: a joiner cuts what stands before it
        # off, and one that opens the turn is dropped. The word holds no request
        # cue, so the question stays with the rest of the word.
        opened = ["问一下，怎么退货"]
        behind = ["好的", "问一下，退款要多久"]
    assert request_spans(f"{word}，怎么退货") == opened
    assert request_spans(f"好的，{word}，退款要多久") == behind


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # The knowledge lane is asked for the question the word opens.
        ("请问，怎么退货", [(Intent.FAQ, "怎么退货")]),
        ("请问一下，怎么退货", [(Intent.FAQ, "怎么退货")]),
        ("麻烦请问一下，怎么退货", [(Intent.FAQ, "怎么退货")]),
        ("请教一下，怎么退货", [(Intent.FAQ, "怎么退货")]),
        ("我想问一下，怎么退货", [(Intent.FAQ, "怎么退货")]),
        ("好的，请问，退款要多久", [(Intent.FAQ, "退款要多久")]),
        ("不好意思，请问，怎么退货", [(Intent.FAQ, "怎么退货")]),
        ("ORD1002 到了，请问，退款要多久", [(Intent.FAQ, "退款要多久")]),
        # A request is read from the text as if the word was not there: it
        # keeps the order and the condition of what stands before the word.
        ("请问，退款 ORD1002", [(Intent.REFUND, "退款 ORD1002")]),
        (
            "请问，退款 ORD1002，原因是损坏",
            [(Intent.REFUND, "退款 ORD1002，原因是损坏")],
        ),
        ("ORD1001 坏了，请问，退款", [(Intent.REFUND, "ORD1001 坏了，退款")]),
        ("如果 ORD1002 坏了，请问，退款", [(Intent.REFUND, "如果 ORD1002 坏了，退款")]),
        ("我想问一下，退货 ORD1002", [(Intent.RETURN, "退货 ORD1002")]),
        (
            "请问，帮我退货 ORD1002，原因是尺寸不合适",
            [(Intent.RETURN, "帮我退货 ORD1002，原因是尺寸不合适")],
        ),
        ("请问，查一下 ORD1002", [(Intent.QUERY_ORDER, "查一下 ORD1002")]),
        ("请问，帮我查一下 ORD1002", [(Intent.QUERY_ORDER, "帮我查一下 ORD1002")]),
        (
            "请问，怎么退货，退款 ORD1002",
            [(Intent.FAQ, "怎么退货"), (Intent.REFUND, "退款 ORD1002")],
        ),
        # A word that closes a question is no frame.
        ("怎么退货，请问", [(Intent.FAQ, "怎么退货")]),
        # A word without a cue stays with its question.
        ("不好意思，怎么取消退款", [(Intent.FAQ, "不好意思，怎么取消退款")]),
        ("问一下，怎么退货", [(Intent.FAQ, "问一下，怎么退货")]),
    ],
)
async def test_the_word_of_asking_is_no_part_of_a_frame(
    query: str, expected: list[tuple[Intent, str]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    # A question is read from the word on. A request, an answer or a text
    # without a label is read from the text as if the word was not there.
    assert requests(result, query) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        ("请问，怎么退货", [(Intent.FAQ, "怎么退货")]),
        ("好的，请问，退款要多久", [(Intent.FAQ, "退款要多久")]),
        ("请问，退款 ORD1002", [(Intent.REFUND, "退款 ORD1002")]),
        ("我想问一下，退货 ORD1002", [(Intent.RETURN, "退货 ORD1002")]),
        ("请问，查一下 ORD1002", [(Intent.QUERY_ORDER, "查一下 ORD1002")]),
        # An answer after the word is the answer alone.
        ("嗯，请问，尺寸不合适", [(Intent.UNKNOWN, "嗯，尺寸不合适")]),
    ],
)
async def test_the_word_of_asking_is_no_answer_to_an_open_prompt(
    turn: str, expected: list[tuple[Intent, str]]
) -> None:
    result = await RuleBasedIntentDetector().detect_multi(
        turn,
        {
            "current_intent": "refund",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": ["reason"],
            "task_executed": False,
        },
    )
    # Text without a label is kept beside an open prompt as its answer. The
    # word is not that text: read alone, it staged the refund of the open
    # task with the word as its reason.
    assert requests(result, turn) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("turn", ["请问", "请问一下", "怎么退货，请问"])
async def test_a_word_of_asking_on_its_own_is_no_frame(turn: str) -> None:
    result = await RuleBasedIntentDetector().detect_multi(
        turn,
        {
            "current_intent": "refund",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": ["reason"],
            "task_executed": False,
        },
    )
    if turn == "怎么退货，请问":
        assert requests(result, turn) == [(Intent.FAQ, "怎么退货")]
        return
    # Beside an open prompt, the word alone was kept as the answer of the
    # prompt: it is neither a frame nor text left without a label.
    assert result.primary.intent is Intent.UNKNOWN
    assert result.primary_query == "" and result.co_detected == []
    assert result.primary.metadata == {
        "method": "rule_based",
        "suppressed_segments": 0,
        "unresolved_segments": 0,
    }


@pytest.mark.parametrize("word", WAYS_OF_ASKING)
def test_a_way_of_asking_on_its_own_holds_no_slot_value(word: str) -> None:
    # The slot node files a short answer whole. The extraction itself reads
    # nothing in the word, for any task: the word alone never carries a slot.
    for intent in sorted(TASK_INTENTS):
        assert extract_slots_from_message(intent, word, {}) == {}
