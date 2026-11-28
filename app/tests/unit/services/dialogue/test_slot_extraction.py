"""Tests for LLM-assisted slot extraction in the task slot pipeline."""

from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import Mock, patch

import pytest

from app.services.dialogue.nodes import NodeFactory
from app.services.dialogue.slot_extraction import (
    _build_prompt,
    llm_extract_slots,
    parse_slot_json,
)
from app.services.dialogue.state import DialogueState
from app.services.llm.base import LLMMessage, LLMResponse, LLMServiceBase


class _StubLLM(LLMServiceBase):
    """Minimal LLMServiceBase stand-in returning canned content."""

    def __init__(self, content: str = "{}") -> None:
        super().__init__(api_key="fake", model="fake")
        self.content = content
        self.calls: list[Any] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(content=self.content, model="fake")

    async def generate_stream(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        yield self.content

    def estimate_tokens(self, text: str) -> int:
        return len(text) // 4

    async def count_tokens(self, messages: list[LLMMessage]) -> int:
        return sum(len(m.content) for m in messages) // 4


class _RaisingLLM(_StubLLM):
    async def generate(
        self,
        messages: list[LLMMessage],
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(messages)
        raise RuntimeError("provider down")


def _factory(llm: LLMServiceBase | None) -> NodeFactory:
    return NodeFactory(
        intent_detector=Mock(),
        slot_filler=None,
        tool_registry=Mock(),
        llm_service=llm,
    )


# ── Module: prompt building ───────────────────────────────────────────────


class TestBuildPrompt:
    def test_prompt_lists_schema_slots_and_existing(self) -> None:
        prompt = _build_prompt("refund", "手机坏了", {"order_id": "A123"})

        assert prompt is not None
        assert "order_id" in prompt
        assert "reason" in prompt
        assert "A123" in prompt
        assert "手机坏了" in prompt

    def test_prompt_none_for_unknown_intent(self) -> None:
        assert _build_prompt("no_such_intent", "hi", {}) is None


# ── Module: response parsing ──────────────────────────────────────────────


class TestParseSlotJson:
    def test_plain_json(self) -> None:
        assert parse_slot_json('{"order_id": "12345"}', "refund") == {"order_id": "12345"}

    def test_code_fenced_json(self) -> None:
        content = '```json\n{"reason": "质量问题"}\n```'
        assert parse_slot_json(content, "refund") == {"reason": "质量问题"}

    def test_unknown_keys_dropped(self) -> None:
        assert parse_slot_json('{"order_id": "1", "evil": "x"}', "refund") == {"order_id": "1"}

    def test_number_coerced(self) -> None:
        assert parse_slot_json('{"amount": "59.9"}', "refund") == {"amount": 59.9}

    def test_bad_number_dropped(self) -> None:
        assert parse_slot_json('{"amount": "很多"}', "refund") == {}

    def test_empty_values_dropped(self) -> None:
        assert parse_slot_json('{"reason": "  "}', "refund") == {}

    def test_invalid_json_returns_empty(self) -> None:
        assert parse_slot_json("抱歉我无法", "refund") == {}

    def test_non_object_json_returns_empty(self) -> None:
        assert parse_slot_json('["order_id"]', "refund") == {}

    def test_values_capped(self) -> None:
        long_value = "x" * 500
        result = parse_slot_json(f'{{"reason": "{long_value}"}}', "refund")
        assert len(result["reason"]) == 200


# ── Module: extraction entry point ────────────────────────────────────────


class TestLLMExtractSlots:
    async def test_returns_only_new_slots(self) -> None:
        llm = _StubLLM('{"order_id": "A1", "reason": "质量问题"}')

        result = await llm_extract_slots("refund", "手机坏了", {"order_id": "A1"}, llm)

        assert result == {"reason": "质量问题"}

    async def test_failure_returns_empty(self) -> None:
        result = await llm_extract_slots("refund", "手机坏了", {}, _RaisingLLM())
        assert result == {}

    async def test_unknown_intent_skips_llm(self) -> None:
        llm = _StubLLM('{"order_id": "1"}')

        result = await llm_extract_slots("chitchat", "hi", {}, llm)

        assert result == {}
        assert llm.calls == []


# ── Node: LLM pass inside collect_slots_node ──────────────────────────────


class TestCollectSlotsNodeLLMPass:
    async def test_regex_hit_skips_llm(self) -> None:
        llm = _StubLLM('{"reason": "x"}')
        factory = _factory(llm)
        state = DialogueState(
            message="订单号12345",
            intent="refund",
            filled_slots={},
            pending_slots=["order_id", "reason"],
        )

        result = await factory.collect_slots_node(state)

        assert result["filled_slots"]["order_id"] == "12345"
        assert llm.calls == []

    async def test_regex_miss_llm_extracts(self) -> None:
        llm = _StubLLM('{"reason": "屏幕刮花"}')
        factory = _factory(llm)
        state = DialogueState(
            message="上周买的手机屏幕刮花了想退",
            intent="refund",
            filled_slots={"order_id": "A99"},
            pending_slots=["reason"],
        )

        result = await factory.collect_slots_node(state)

        # LLM value landed; the whole-message heuristic must not have
        # fired (it would have assigned the message to "reason").
        assert result["filled_slots"]["reason"] == "屏幕刮花"
        assert len(llm.calls) == 1

    async def test_llm_error_falls_back_to_heuristic(self) -> None:
        llm = _RaisingLLM()
        factory = _factory(llm)
        state = DialogueState(
            message="坏的",
            intent="refund",
            filled_slots={"order_id": "A99"},
            pending_slots=["reason"],
        )

        result = await factory.collect_slots_node(state)

        assert len(llm.calls) == 1  # LLM was attempted
        assert result["filled_slots"]["reason"] == "坏的"  # heuristic fired

    async def test_heuristic_order_id_keeps_the_order_id_shape(self) -> None:
        # The heuristic used to file "坏的" as the order number of the refund.
        factory = _factory(None)
        state = DialogueState(
            message="坏的",
            intent="refund",
            filled_slots={},
            pending_slots=["order_id", "reason"],
        )

        result = await factory.collect_slots_node(state)

        assert result["filled_slots"] == {}
        assert result["pending_slots"] == ["order_id", "reason"]

    async def test_disabled_flag_skips_llm(self) -> None:
        from app.config.settings import get_settings

        llm = _StubLLM('{"reason": "x"}')
        factory = _factory(llm)
        state = DialogueState(
            message="上周买的手机屏幕刮花了想退",
            intent="refund",
            filled_slots={"order_id": "A99"},
            pending_slots=["reason"],
        )

        with patch.object(get_settings(), "SLOT_LLM_EXTRACTION_ENABLED", False):
            result = await factory.collect_slots_node(state)

        assert llm.calls == []
        # Flag off restores pre-LLM behavior exactly: short message
        # without task keywords is assigned to the first missing slot.
        assert result["filled_slots"]["reason"] == "上周买的手机屏幕刮花了想退"

    async def test_no_pending_slots_skips_llm(self) -> None:
        llm = _StubLLM('{"reason": "x"}')
        factory = _factory(llm)
        state = DialogueState(
            message="手机坏了",
            intent="refund",
            filled_slots={},
            pending_slots=[],
        )

        await factory.collect_slots_node(state)

        assert llm.calls == []

    async def test_acknowledgement_answer_is_not_sent_to_the_llm(self) -> None:
        llm = _StubLLM('{"reason": "yes"}')
        factory = _factory(llm)
        state = DialogueState(
            message="yes",
            intent="refund",
            filled_slots={"order_id": "A99"},
            pending_slots=["reason"],
        )

        result = await factory.collect_slots_node(state)

        # "yes" to "what is the reason?" names no reason.
        assert llm.calls == []
        assert result["filled_slots"] == {"order_id": "A99"}
        assert result["pending_slots"] == ["reason"]

    async def test_llm_order_id_keeps_the_order_id_shape(self) -> None:
        llm = _StubLLM('{"order_id": "yes"}')
        factory = _factory(llm)
        state = DialogueState(
            message="订单号我记不清了",
            intent="refund",
            filled_slots={},
            pending_slots=["order_id", "reason"],
        )

        result = await factory.collect_slots_node(state)

        assert len(llm.calls) == 1
        assert result["filled_slots"] == {}
        assert result["pending_slots"] == ["order_id", "reason"]

    @pytest.mark.parametrize(
        ("turn", "content"),
        [
            ("ORD1001", '{"reason": "ORD1001"}'),
            ("ORD1002", '{"reason": "ORD1002"}'),
            ("订单号 ORD1001", '{"reason": "ORD1001", "order_id": "ORD1001"}'),
        ],
    )
    async def test_llm_reason_is_not_taken_from_an_order_number(
        self, turn: str, content: str
    ) -> None:
        llm = _StubLLM(content)
        factory = _factory(llm)
        state = DialogueState(
            message=turn,
            intent="refund",
            filled_slots={"order_id": "A99"},
            pending_slots=["reason"],
        )

        result = await factory.collect_slots_node(state)

        # The number answers the order question, which is not open.
        assert result["filled_slots"] == {"order_id": "A99"}
        assert result["pending_slots"] == ["reason"]

    async def test_llm_order_of_an_order_number_answer_fills_the_open_order(self) -> None:
        llm = _StubLLM('{"order_id": "ORD1002", "reason": "ORD1002"}')
        factory = _factory(llm)
        state = DialogueState(
            message="ORD1002",
            intent="refund",
            filled_slots={},
            pending_slots=["order_id", "reason"],
        )

        result = await factory.collect_slots_node(state)

        # The order is the answer; the reason is still asked.
        assert result["filled_slots"] == {"order_id": "ORD1002"}
        assert result["pending_slots"] == ["reason"]

    async def test_llm_order_of_a_complaint_answer_fills_the_optional_order(self) -> None:
        llm = _StubLLM('{"order_id": "ORD1001", "category": "ORD1001"}')
        factory = _factory(llm)
        state = DialogueState(
            message="ORD1001",
            intent="complaint",
            filled_slots={},
            pending_slots=["category", "description"],
        )

        result = await factory.collect_slots_node(state)

        # The order of a complaint is optional: the number still fills it.
        assert result["filled_slots"] == {"order_id": "ORD1001"}
        assert result["pending_slots"] == ["category", "description"]


# ── Finding ① (2026-09-30): rule-path resilience under extractor outage ───


# The exact message a live demo visitor sent while the extractor LLM leg
# was down (GLM 429 storm): the complaint flow re-prompted "What would
# you like to complain about?" forever because no rule path could fill
# the pattern-less category slot.
LIVE_EN_COMPLAINT = (
    "I want to file a complaint: product quality, the screen of my ORD1001 order arrived cracked"
)


class TestComplaintCategoryRulePatterns:
    """category must be regex-extractable from both languages."""

    def test_live_english_message_fills_category(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message("complaint", LIVE_EN_COMPLAINT, {})

        assert result.get("category")
        assert "quality" in result["category"].lower()

    def test_category_value_is_the_keyword_not_the_message(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message("complaint", LIVE_EN_COMPLAINT, {})

        # The slot value must stay a bounded keyword — the ticket needs
        # a category, not the 90-character message.
        assert len(result["category"]) <= 40

    @pytest.mark.parametrize(
        "message",
        ["我要投诉商品质量", "物流配送太慢了我要投诉", "服务态度太差了"],
    )
    def test_chinese_category_keywords_fill(self, message: str) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message("complaint", message, {})

        assert result.get("category")

    def test_complaint_order_id_requires_digits(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message("complaint", LIVE_EN_COMPLAINT, {})

        # A "(?:order)\s*([A-Za-z0-9]{3,})"-style pattern would capture
        # the word after "order" ("arrived") as the order id.
        assert result.get("order_id") in (None, "ORD1001")


class TestRefundReasonEnglishPatterns:
    """refund/return reason patterns were zh-only — under the same
    extractor outage an English "because it arrived broken" could never
    fill reason, looping the refund flow the same way."""

    def test_because_phrase(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message("refund", "because it arrived broken", {})

        assert result.get("reason") == "it arrived broken"

    def test_damage_keyword(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message("return", "item arrived damaged", {})

        assert result.get("reason")

    def test_chinese_reason_patterns_unchanged(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message("refund", "因为质量问题", {})

        assert result.get("reason") == "质量问题"


class TestComplaintDescriptionOutageTerminator:
    """With the LLM extractor unavailable, complaint collection must
    still terminate — the live loop re-prompted forever on messages the
    whole-message heuristic rejects (≥30 chars or task keywords)."""

    async def test_live_message_completes_both_slots_without_llm(self) -> None:
        factory = _factory(_StubLLM("{}"))
        state = DialogueState(
            message=LIVE_EN_COMPLAINT,
            intent="complaint",
            filled_slots={},
            pending_slots=["category", "description"],
        )

        result = await factory.collect_slots_node(state)

        assert result["pending_slots"] == []
        assert "quality" in result["filled_slots"]["category"].lower()
        assert "cracked" in result["filled_slots"]["description"]

    async def test_long_description_answer_under_llm_outage(self) -> None:
        """Turn 2 of the loop: category already filled, extractor LLM
        raising, answer longer than the heuristic's 30-char ceiling."""
        factory = _factory(_RaisingLLM())
        state = DialogueState(
            message="the screen is cracked and it arrived that way",
            intent="complaint",
            filled_slots={"category": "product quality"},
            pending_slots=["description"],
        )

        result = await factory.collect_slots_node(state)

        assert result["pending_slots"] == []
        assert "cracked" in result["filled_slots"]["description"]

    async def test_pure_order_id_turn_is_not_the_description(self) -> None:
        """A structured answer (order number) must not be swallowed as
        the free-form description."""
        factory = _factory(_StubLLM("{}"))
        state = DialogueState(
            message="my order is ORD1001",
            intent="complaint",
            filled_slots={"category": "product quality"},
            pending_slots=["description"],
        )

        result = await factory.collect_slots_node(state)

        assert "description" not in result["filled_slots"]


class TestReasonValueHoldsTheReasonAlone:
    """The reason slot stores the reason, not what follows it in the turn.

    The patterns take up to 20 (zh) / 40 (en) characters after the cue, so
    the value kept a softener ("原因是损坏，如果方便的话"), a question tag,
    the sentence terminator, or the next request ("原因是损坏，帮我退货
    ORD1002，原因是尺寸不合适" → "损坏，帮我退货 ORD1002，原因是尺").
    """

    @pytest.mark.parametrize(
        ("intent", "message", "expected"),
        [
            # A softener or a politeness note after the reason.
            ("refund", "退款 ORD1001，原因是损坏，如果方便的话", "损坏"),
            (
                "refund",
                "退款 ORD1001，原因是损坏，可以的话，帮我退货 ORD1002，原因是尺寸不合适",
                "损坏",
            ),
            (
                "return",
                "退货 ORD1002，因为尺码偏小，穿着不合身，如果方便的话",
                "尺码偏小，穿着不合身",
            ),
            ("refund", "退款 ORD1001，原因是损坏，麻烦的话明天处理", "损坏"),
            ("refund", "退款 ORD1001，原因是坏了，不急", "坏了"),
            ("refund", "退款 ORD1001，原因是坏了，谢谢", "坏了"),
            ("refund", "Refund order ORD1001 because damaged, if possible", "damaged"),
            (
                "refund",
                "Refund order ORD1001 because it is damaged, if possible. Return order ORD1002",
                "it is damaged",
            ),
            ("return", "Return order ORD1002 because it does not fit, please", "it does not fit"),
            ("refund", "Refund order ORD1001 because it is broken, thanks", "it is broken"),
            ("refund", "Refund order ORD1001 because damaged, no rush, thanks", "damaged"),
            # The sentence terminator and the sentence after it.
            ("refund", "退款 ORD1001，原因是损坏。", "损坏"),
            ("refund", "退款 ORD1001，原因是质量有问题！", "质量有问题"),
            ("refund", "退款 ORD1001，因为尺寸不合适？", "尺寸不合适"),
            (
                "refund",
                "如果方便的话。帮我退款 ORD1001，原因是损坏。如果 ORD1002 坏了。退款 ORD1002，原因是损坏",
                "损坏",
            ),
            (
                "refund",
                "If needed. Refund order ORD1001 because damaged. Return order ORD1002 because wrong size",
                "damaged",
            ),
            ("refund", "Refund order ORD1001. Reason: damaged. Thanks", "damaged"),
            # A second request in the same sentence.
            ("refund", "退款 ORD1001，原因是损坏；帮我退货 ORD1002", "损坏"),
            ("refund", "退款 ORD1001，原因是损坏，帮我退货 ORD1002，原因是尺寸不合适", "损坏"),
            ("refund", "退款 ORD1001，原因是损坏，退货 ORD1002，原因是尺寸不合适", "损坏"),
            (
                "refund",
                "Refund order ORD1001 because it is damaged; return order ORD1002",
                "it is damaged",
            ),
            (
                "refund",
                "Refund order ORD1001 because damaged, return order ORD1002 because wrong size",
                "damaged",
            ),
            # A closing question tag.
            ("return", "退货 ORD1002，原因是尺寸不合适，对吗", "尺寸不合适"),
            ("refund", "退款 ORD1001，原因是不想要了，可以吗", "不想要了"),
            ("refund", "退款 ORD1001，原因是尺寸不合适，对吗？如果不合适我想退货", "尺寸不合适"),
            ("refund", "Refund order ORD1001 because it is damaged, right?", "it is damaged"),
            # A reason of several clauses stays whole.
            ("refund", "退款 ORD1001，原因是商品有划痕，包装也破了", "商品有划痕，包装也破了"),
            ("refund", "退款 ORD1001，原因是尺寸不合适，穿着不合身", "尺寸不合适，穿着不合身"),
            (
                "refund",
                "退款 ORD1001，原因是质量问题，另外物流也太慢了",
                "质量问题，另外物流也太慢了",
            ),
            (
                "refund",
                "Refund order ORD1001 because it arrived broken, the box was crushed",
                "it arrived broken, the box was crushed",
            ),
            (
                "refund",
                "退款 ORD1001，原因是收到的是 3.5 米的，太长了",
                "收到的是 3.5 米的，太长了",
            ),
            ("refund", "退款 ORD1001，原因是 e.g. 尺寸不对", "e.g. 尺寸不对"),
            # A clause that declines at every prompt ends the reason of a request.
            ("refund", "退款 ORD1002，原因是损坏，我不用了", "损坏"),
            ("refund", "退款 ORD1002，原因是损坏，不用了", "损坏"),
            ("refund", "退款 ORD1002，原因是买多了，那算了", "买多了"),
            (
                "refund",
                "Refund order ORD1002 because it arrived broken, never mind",
                "it arrived broken",
            ),
            ("refund", "Refund order ORD1002 because damaged, forget it", "damaged"),
            ("refund", "Refund order ORD1002 because it broke, stop", "it broke"),
            ("refund", "Refund order ORD1002 because it broke, I changed my mind", "it broke"),
            # The words are the reason itself, or a clause of it.
            ("return", "退货 ORD1002，原因是不想要了", "不想要了"),
            ("refund", "退款 ORD1002，原因是用不了", "用不了"),
            ("refund", "退款 ORD1002，原因是买多了，不想留了", "买多了，不想留了"),
            ("return", "退货 ORD1002，原因是尺寸不合适，不要了", "尺寸不合适，不要了"),
            ("return", "退货 ORD1001，原因是颜色不对，不想要了", "颜色不对，不想要了"),
            (
                "refund",
                "Refund order ORD1002 because it broke, I no longer need it",
                "it broke, I no longer need it",
            ),
            # An answer that carries the cue states no request: the clause is
            # part of its reason, as it is without the cue.
            ("return", "原因是尺寸不合适，不换了", "尺寸不合适，不换了"),
            ("refund", "because it broke, never mind", "it broke, never mind"),
            # A reason without any of these is unchanged.
            ("refund", "因为质量问题", "质量问题"),
            ("refund", "because it arrived broken", "it arrived broken"),
            ("return", "item arrived damaged", "damaged"),
        ],
    )
    def test_reason_ends_where_the_reason_ends(
        self, intent: str, message: str, expected: str
    ) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message(intent, message, {})

        assert result.get("reason") == expected

    @pytest.mark.parametrize(
        ("intent", "message"),
        [
            ("refund", "退款 ORD1001，原因是，可以的话"),
            ("refund", "退款 ORD1001，原因是。"),
            ("refund", "Refund order ORD1001 because , if possible"),
        ],
    )
    def test_nothing_after_the_cue_leaves_the_reason_unfilled(
        self, intent: str, message: str
    ) -> None:
        from app.services.slot_filling.slot_types import extract_slots_from_message

        result = extract_slots_from_message(intent, message, {})

        assert "reason" not in result


class TestReasonAnswerHoldsTheReasonAlone:
    """An answer to the reason prompt gets the clip of a captured reason.

    A clause that declines ends the reason of a request only (the class
    before): an answer that ends in one states a reason of the item.
    """

    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            ("尺寸不合适，可以的话", "尺寸不合适"),
            ("尺寸不合适。", "尺寸不合适"),
            ("不想要了，对吗", "不想要了"),
            # An answer that ends in a decline clause states one reason of the
            # item: the clause ends the reason of a request only.
            ("坏了，不用了", "坏了，不用了"),
            ("it broke, never mind", "it broke, never mind"),
            ("坏了，谢谢", "坏了"),
            ("尺码偏小，穿着不合身", "尺码偏小，穿着不合身"),
            ("不好吃", "不好吃"),
        ],
    )
    async def test_reason_answer_keeps_the_reason_alone(self, answer: str, expected: str) -> None:
        factory = _factory(_StubLLM("{}"))
        state = DialogueState(
            message=answer,
            intent="refund",
            filled_slots={"order_id": "ORD1001"},
            pending_slots=["reason"],
        )

        result = await factory.collect_slots_node(state)

        assert result["filled_slots"]["reason"] == expected


class TestFrameOrderComesFromTheRequestTargets:
    """Shared-target expansion binds every frame to an order of the request."""

    @pytest.mark.parametrize(
        ("message", "entity_index", "expected"),
        [
            # The order in the reason stood before a second order of the request.
            (
                "退货 ORD1001，原因是 ORD1002 发错货了而且包装也坏了看着像被人拆过，ORD1003 也退",
                1,
                "ORD1003",
            ),
            # The orders of the request itself.
            ("退款 ORD1001 和 ORD1002", 1, "ORD1002"),
            ("退货 ORD1001 和 ORD1002，原因是 ORD1003 发错货了", 1, "ORD1002"),
            ("Refund orders ORD1001 and ORD1002 because damaged", 1, "ORD1002"),
            ("退货 ORD1001，原因是 ORD1002 发错货了", 0, "ORD1001"),
            # A stated reason leads in to the request: its order is not the
            # target of the request.
            ("因为 ORD1002 发错货了所以退款 ORD1001", 0, "ORD1001"),
            ("因为 ORD1002 发错货了，ORD1001 我要退货", 0, "ORD1001"),
            ("因为 ORD1002 发错货了所以 ORD1001 我要退货", 0, "ORD1001"),
            ("因为 ORD1001 和 ORD1002 坏了我想退货", 0, "ORD1001"),
            ("因为 ORD1001 和 ORD1002 坏了我想退货", 1, "ORD1002"),
        ],
    )
    def test_frame_takes_the_target_of_its_index(
        self, message: str, entity_index: int, expected: str
    ) -> None:
        from app.services.slot_filling.slot_types import extract_slots_for_frame

        result = extract_slots_for_frame("refund", message, {}, entity_index)

        assert result["order_id"] == expected

    def test_leading_reason_stays_available_to_its_request(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_for_frame

        result = extract_slots_for_frame("refund", "因为尺寸不合适所以退款 ORD1001", {}, 0)

        assert result["order_id"] == "ORD1001"
        assert result["reason"]

    @pytest.mark.parametrize(
        ("intent", "message", "order"),
        [
            # The request is a clause of its own after the reason: its order is
            # its own, and the reason stays with it.
            ("refund", "因为 ORD1002 发错货了，退款 ORD1001", "ORD1001"),
            ("return", "因为 ORD1002 的退款被拒绝了，退货 ORD1001", "ORD1001"),
            ("return", "因为 ORD1002 发错货了。我要退货", "ORD1002"),
            ("return", "因为尺寸不合适。退货 ORD1001", "ORD1001"),
            ("refund", "Because order ORD1002 was wrong, refund order ORD1001", "ORD1001"),
            ("return", "因为退款 ORD1002 被拒绝了所以 ORD1001 我要退货", "ORD1001"),
        ],
    )
    def test_request_after_a_reason_keeps_the_reason(
        self, intent: str, message: str, order: str
    ) -> None:
        from app.services.slot_filling.slot_types import extract_slots_for_frame

        result = extract_slots_for_frame(intent, message, {}, 0)

        assert result["order_id"] == order
        assert result["reason"]


class TestReasonEndsInFrontOfItsRequest:
    """A stated reason that leads in to its request ends where the request starts."""

    @pytest.mark.parametrize(
        ("intent", "message", "expected"),
        [
            # No separator parts the reason from the request: the value ran
            # into the request and stopped at the character cap.
            ("refund", "因为 ORD1002 发错货了所以退款 ORD1001", "ORD1002 发错货了"),
            ("return", "因为尺寸不合适所以退货 ORD1001", "尺寸不合适"),
            ("return", "因为 ORD1002 坏了所以我要退货 ORD1001", "ORD1002 坏了"),
            ("return", "因为 ORD1002 发错货了想退货 ORD1001", "ORD1002 发错货了"),
            ("return", "因为尺寸不合适就退货 ORD1001", "尺寸不合适"),
            ("return", "因为 ORD1002 发错货了所以 ORD1001 我要退货", "ORD1002 发错货了"),
            ("refund", "由于 ORD1002 发错货了所以退款 ORD1001", "ORD1002 发错货了"),
            ("refund", "原因是 ORD1002 发错货了所以退款 ORD1001", "ORD1002 发错货了"),
            ("return", "因为 ORD1002 发错货了所以我要退货", "ORD1002 发错货了"),
            ("refund", "因为 ORD1002 发错货了所以退款", "ORD1002 发错货了"),
            ("return", "因为申请退款被拒绝了所以 ORD1001 我要退货", "申请退款被拒绝了"),
            ("return", "因为退款 ORD1002 被拒绝了所以 ORD1001 我要退货", "退款 ORD1002 被拒绝了"),
            ("return", "因为 ORD1002 的退款被拒绝了所以退货 ORD1001", "ORD1002 的退款被拒绝了"),
            ("return", "因为质量有问题所以退货 ORD1001", "质量有问题"),
            # The words that lead into the request are no part of the reason.
            ("refund", "因为 ORD1002 发错货了所以请退款 ORD1001", "ORD1002 发错货了"),
            ("refund", "因为 ORD1002 发错货了所以帮我退款 ORD1001", "ORD1002 发错货了"),
            ("refund", "因为 ORD1002 发错货了所以我想请帮我退款 ORD1001", "ORD1002 发错货了"),
            ("return", "因为尺码买错了我要退货 ORD1001", "尺码买错了"),
            ("return", "因为商家不理我所以要退货 ORD1001", "商家不理我"),
            # A modal that opens the reason is its own.
            ("return", "因为要出差所以退货 ORD1001", "要出差"),
            ("return", "因为 ORD1002 坏了还是退货 ORD1001", "ORD1002 坏了"),
            # A word of the reason that ends in a modal stays whole.
            ("return", "因为没想要所以退货 ORD1001", "没想要"),
            ("return", "因为我不想要了所以退货 ORD1001", "我不想要了"),
            # A bare verb that ends the text is the request.
            ("return", "因为 ORD1002 发错货了所以换货", "ORD1002 发错货了"),
            ("refund", "因为 ORD1002 发错货了所以退款吧", "ORD1002 发错货了"),
            # The subject of the request is no part of the reason; a 我 that
            # the reason needs stays ("不理我").
            ("return", "因为 ORD1002 坏了所以 ORD1001 退货", "ORD1002 坏了"),
            ("return", "因为商家不理我退货 ORD1001", "商家不理我"),
            ("return", "因为坏了就要退货 ORD1001", "坏了"),
            ("return", "因为 ORD1002 坏了所以我想请帮我退货 ORD1001", "ORD1002 坏了"),
            # A modal behind a connective is the reason's own, as is one that
            # opens the reason.
            ("return", "因为size不是我想要所以退货 ORD1001", "size不是我想要"),
            ("return", "因为我要出差所以退货 ORD1001", "我要出差"),
            ("return", "因为不能穿所以退货 ORD1001", "不能穿"),
            ("return", "因为太重了我想换货", "太重了"),
            # Other connectives and politeness words.
            ("return", "由于 ORD1002 坏了因此我要退货 ORD1001", "ORD1002 坏了"),
            ("return", "因为 ORD1002 坏了于是退货 ORD1001", "ORD1002 坏了"),
            ("return", "因为 ORD1002 坏了那就退货 ORD1001", "ORD1002 坏了"),
            ("refund", "因为 ORD1002 发错货了所以麻烦退款 ORD1001", "ORD1002 发错货了"),
            ("refund", "因为 ORD1002 发错货了所以请帮我退款 ORD1001", "ORD1002 发错货了"),
            # A reason of two characters, and a request that names no order.
            ("return", "因为坏了所以退货 ORD1001", "坏了"),
            ("return", "因为 ORD1002 坏了所以我要退货", "ORD1002 坏了"),
            # A separator ended the value before: it is the same value.
            ("refund", "因为 ORD1002 发错货了，退款 ORD1001", "ORD1002 发错货了"),
            ("refund", "因为 ORD1002 发错货了。退款 ORD1001", "ORD1002 发错货了"),
            ("return", "因为尺寸不合适，可以的话退货 ORD1001", "尺寸不合适"),
            ("return", "因为 ORD1002 坏了的话，退货 ORD1001", "ORD1002 坏了的话"),
            # English
            (
                "refund",
                "Because order ORD1002 was wrong I want to refund order ORD1001",
                "order ORD1002 was wrong",
            ),
            ("refund", "Because it broke, can you refund order ORD1001", "it broke"),
            (
                "return",
                "Because it arrived broken so please return order ORD1001",
                "it arrived broken",
            ),
            (
                "refund",
                "Because order ORD1002 was wrong, refund order ORD1001",
                "order ORD1002 was wrong",
            ),
            ("refund", "Because it broke and I need to refund order ORD1001", "it broke"),
            ("refund", "Because it broke but please refund order ORD1001", "it broke"),
            ("return", "Because it broke so I want to return order ORD1001", "it broke"),
            (
                "refund",
                "Because I changed my mind I want to refund order ORD1001",
                "I changed my mind",
            ),
            (
                "refund",
                "Because the box was broken I would like to refund order ORD1001",
                "the box was broken",
            ),
            # The reason comes after the request, or nothing follows the
            # reason: the reading of the whole message stands.
            ("refund", "退款 ORD1001，原因是 ORD1002 发错货了", "ORD1002 发错货了"),
            ("refund", "退款 ORD1001，因为尺寸不合适", "尺寸不合适"),
            (
                "refund",
                "我昨天买了 ORD1002，因为 ORD1003 发错货了，退款 ORD1001",
                "ORD1003 发错货了",
            ),
            ("refund", "因为 ORD1002 发错货了", "ORD1002 发错货了"),
        ],
    )
    def test_reason_ends_in_front_of_its_request(
        self, intent: str, message: str, expected: str
    ) -> None:
        from app.services.slot_filling.slot_types import extract_slots_for_frame

        result = extract_slots_for_frame(intent, message, {}, 0)

        assert result["reason"] == expected

    def test_a_reason_given_before_is_kept(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_for_frame

        result = extract_slots_for_frame(
            "refund", "因为 ORD1002 发错货了所以退款 ORD1001", {"reason": "质量问题"}, 0
        )

        assert result["reason"] == "质量问题"
        assert result["order_id"] == "ORD1001"

    def test_a_read_takes_no_reason(self) -> None:
        from app.services.slot_filling.slot_types import extract_slots_for_frame

        result = extract_slots_for_frame(
            "track_shipping", "因为 ORD1002 发错货了所以查一下 ORD1001 到哪了", {}, 0
        )

        assert result == {"order_id": "ORD1001"}
