"""Compiled dialogue journeys using the real rule detector, not verdict fixtures."""

import time
from typing import Any

import pytest

from app.services.intent.rule_based import RuleBasedIntentDetector
from app.tests.integration.test_multi_intent_queue import invoke, setup_graph


@pytest.mark.parametrize("fallback", [False, True])
async def test_hybrid_annotation_preserves_primary_admission_semantics(fallback: bool) -> None:
    from unittest.mock import AsyncMock, Mock, patch

    from app.core.exceptions import ExternalServiceError
    from app.models.enums.intent import Intent
    from app.services.intent.base import IntentDetection, IntentResult
    from app.services.intent.hybrid import HybridIntentDetector

    rule = RuleBasedIntentDetector()
    detection = IntentDetection(
        primary=IntentResult(Intent.REFUND, 0.8),
        primary_query="source",
        speech_act="conditional",
        entity_index=1,
    )
    llm = Mock()
    llm.detect_multi = AsyncMock(side_effect=ExternalServiceError(service="llm", message="outage"))
    with patch.object(rule, "detect_multi", AsyncMock(return_value=detection)):
        result = await HybridIntentDetector(
            rule, llm, confidence_threshold=0.9 if fallback else 0.7
        ).detect_multi("source")
    assert result.speech_act == "conditional"
    assert result.entity_index == 1


async def test_legacy_llm_subclass_keeps_custom_single_intent_contract() -> None:
    from typing import Any
    from unittest.mock import Mock

    from app.models.enums.intent import Intent
    from app.services.intent.base import IntentResult
    from app.services.intent.llm_based import LLMIntentDetector

    class CustomIntentLeg(LLMIntentDetector):
        async def detect_with_confidence(
            self, query: str, context: dict[str, Any] | None = None
        ) -> IntentResult:
            assert query == "headache" and context == {"custom": True}
            return IntentResult(Intent.GENERAL_KNOWLEDGE, 0.9)

    service = Mock()
    result = await CustomIntentLeg(service).detect_multi("headache", {"custom": True})
    assert result.primary.intent is Intent.GENERAL_KNOWLEDGE
    service.generate.assert_not_called()


async def test_descriptive_lead_in_is_context_not_a_discarded_request() -> None:
    query = "This thing arrived broken and I want to file a complaint: ORD1001 screen cracked"
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert result.primary.intent.value == "complaint"
    assert (result.primary_query or query) == query
    assert not result.co_detected


async def test_real_two_order_reads_complete_in_source_order() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "query order ORD1001; track my package ORD1002")
    assert [(intent, args["order_id"]) for intent, args in calls] == [
        ("query_order", "ORD1001"),
        ("track_shipping", "ORD1002"),
    ]
    assert not result["state_stack"]
    assert len(result["executed_tools"]) == 2


async def test_real_same_label_writes_require_two_confirmations() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(
        graph,
        "refund order ORD1001 because damaged; refund order ORD1002 because defective",
    )
    assert not calls
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    second = await invoke(graph, "yes")
    assert [(intent, args["order_id"]) for intent, args in calls] == [("refund", "ORD1001")]
    assert second["pending_confirmation"]["args"]["order_id"] == "ORD1002"
    assert (
        staged["pending_confirmation"]["action_id"] != second["pending_confirmation"]["action_id"]
    )
    done = await invoke(graph, "yes")
    assert [args["order_id"] for _, args in calls] == ["ORD1001", "ORD1002"]
    assert not done["pending_confirmation"] and not done["state_stack"]


async def test_real_policy_question_never_stages_return() -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "return policy")
    assert not calls and not result.get("pending_confirmation")
    faq.match.assert_awaited_once_with("return policy")


async def test_real_stand_alone_advice_question_takes_the_faq_lane() -> None:
    # "Should I return ...?" asks whether returning is advisable. It used to
    # stage a return of the order it mentions.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "Should I return order ORD1001?")
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("filled_slots")
    faq.match.assert_awaited_once_with("Should I return order ORD1001?")


async def test_real_advice_question_never_stages_the_write() -> None:
    # The advice question follows a clause that rules a refund out. Staging a
    # return of that clause's order answered a request nobody made.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "Do not refund ORD1001; should I return it because damaged")
    assert not calls and not result.get("pending_confirmation")
    assert not result["state_stack"]
    assert faq.match.await_args.args == ("should I return it because damaged",)


@pytest.mark.parametrize(
    "query",
    [
        "应该退货 ORD1001，原因是尺寸不合适，对吗",
        "有必要退货 ORD1001，原因是尺寸不合适，对吗",
        "我应该退货 ORD1001，因为尺寸不合适，对吧",
        "应该退货 ORD1001，原因是尺寸不合适吗",
        "是否应该退货 ORD1001",
        "是否有必要退货 ORD1001",
        "我应不应该退货 ORD1001",
        "我应该退货 ORD1001 还是换个尺寸",
        "应该退货 ORD1001 还是继续用",
        "应该退货 ORD1001 呢",
        "我应该退货 ORD1001 不",
        "应该退货 ORD1001 对吧",
        "请问应该退货 ORD1001",
        "你应该退货 ORD1001 吗",
        "是否退货 ORD1001",
        "有没有必要退货 ORD1001",
    ],
)
async def test_real_advice_question_without_a_near_particle_stages_nothing(query: str) -> None:
    # The question particle stood more than 16 characters after the write, or
    # the question had none. The advice question became a return or a refund
    # frame, and "yes" ran it.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    assert not result.get("state_stack")
    # The FAQ lane takes the whole message, and no frame waits in the queue.
    assert faq.match.await_args.args == (query,)
    assert "co_detected" not in result or not result["co_detected"]
    done = await invoke(graph, "yes")
    assert not calls
    assert not done.get("pending_confirmation")


@pytest.mark.parametrize(
    ("query", "intent", "order"),
    [
        ("可以。帮我退款 ORD1001，原因是损坏", "refund", "ORD1001"),
        ("好的。帮我退款 ORD1001，原因是损坏", "refund", "ORD1001"),
        ("可以。另外帮我退货 ORD1002，原因是尺寸不合适", "return", "ORD1002"),
    ],
)
async def test_real_confirm_word_with_nothing_to_confirm_stages_the_request_after_it(
    query: str, intent: str, order: str
) -> None:
    # The confirm word became a confirm frame: the turn answered "confirmed"
    # and the request after it stayed in the queue for good.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert result["intent"] == intent
    assert result["pending_confirmation"]["intent"] == intent
    assert result["pending_confirmation"]["args"]["order_id"] == order
    assert not result.get("admission_clarify")
    assert not calls
    assert not result.get("state_stack")
    done = await invoke(graph, "yes")
    assert [(name, args.get("order_id")) for name, args in calls] == [(intent, order)]
    assert not done.get("pending_confirmation")


async def test_real_acknowledgement_before_a_read_runs_the_read() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "好的。查一下 ORD1001 到哪了")
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", "ORD1001")]
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    assert not result.get("state_stack")


async def test_real_status_question_stays_a_history_clarification() -> None:
    # "Has this order been returned?" reached the FAQ lane as a question
    # about what to do. It is a question about what was done.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "这个订单是不是退货了")
    assert result["admission_clarify"]
    faq.match.assert_not_awaited()
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")


COMPLETION_QUESTIONS = [
    "退款到账了吗",
    "我的退款到了没",
    "退货签收了没有",
    "退款处理完了吗",
    "换货到了吗",
    "退款还在审核中吗",
    "Has my refund for order ORD1001 been processed?",
    "Did you receive my return for order ORD1001?",
    "Has my refund arrived yet?",
    "Is my refund done yet?",
    "Where is my refund?",
]


@pytest.mark.parametrize("query", COMPLETION_QUESTIONS)
async def test_real_completion_question_opens_no_write_flow(query: str) -> None:
    # Each form was taken for the write itself: the assistant asked for the
    # order and the reason, and staged the write once they were given.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert result["admission_clarify"]
    faq.match.assert_not_awaited()
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")


@pytest.mark.parametrize(
    "question",
    [
        *COMPLETION_QUESTIONS,
        # It read as the command that drops the staged write, and answered
        # that the current operation was cancelled.
        "取消成功了吗",
    ],
)
async def test_real_completion_question_keeps_a_staged_write(question: str) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "退款 ORD1001，原因是损坏")
    assert (staged.get("pending_confirmation") or {}).get("intent") == "refund"
    result = await invoke(graph, question)
    assert result["admission_clarify"]
    # The question neither runs nor discards the write that waits for "确认".
    assert result.get("pending_confirmation") == staged.get("pending_confirmation")
    assert not calls
    faq.match.assert_not_awaited()


async def test_real_cancellation_question_never_reads_as_the_cancel_command() -> None:
    # With nothing pending it still answered that the current operation was
    # cancelled, to a customer who asked whether a cancellation had succeeded.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "取消成功了吗")
    assert result["admission_clarify"]
    assert "取消" not in result["response"]
    assert not calls


async def test_real_polite_request_with_a_question_particle_still_stages() -> None:
    # The particle made it an advice question on HEAD; the request was held back.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    query = "应该退货 ORD1001，尺寸不合适，帮我退好吗"
    result = await invoke(graph, query)
    assert result["intent"] == "return"
    assert not result.get("admission_clarify")
    assert not calls
    faq.match.assert_not_awaited()
    # The reason stands in the next clause, so the frame asks for it.
    answered = await invoke(graph, "原因是尺寸不合适")
    assert answered["pending_confirmation"]["intent"] == "return"
    assert answered["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    done = await invoke(graph, "yes")
    assert [(name, item["order_id"]) for name, item in calls] == [("return", "ORD1001")]
    assert not done["pending_confirmation"]


@pytest.mark.parametrize(
    "query",
    [
        "Skip the refund, just track order ORD1001",
        "I would skip the refund for order ORD1001 and just track it",
    ],
)
async def test_real_skipped_write_is_never_staged(query: str) -> None:
    # The clause before "just" became a refund frame of its own. It asked for
    # the order number, and "yes" then ran a refund nobody asked for.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", "ORD1001")]
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    assert not result.get("state_stack")
    done = await invoke(graph, "yes")
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", "ORD1001")]
    assert not done.get("pending_confirmation")


async def test_real_request_phrased_as_a_question_still_stages() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "Can I get a refund for order ORD1001 because damaged?")
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    assert not calls


@pytest.mark.parametrize(
    "query,intent,args",
    [
        ("应该退款 ORD1001，原因是损坏", "refund", {"order_id": "ORD1001", "reason": "损坏"}),
        (
            "有必要退货 ORD1001，原因是尺寸不合适",
            "return",
            {"order_id": "ORD1001", "reason": "尺寸不合适"},
        ),
    ],
)
async def test_real_advice_form_without_a_question_still_stages(
    query: str, intent: str, args: dict[str, str]
) -> None:
    # 该/应该 without 吗 tells the assistant what to do. The advice rule
    # routed these requests to the FAQ lane and staged nothing.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, query)
    assert staged["pending_confirmation"]["intent"] == intent
    assert staged["pending_confirmation"]["args"] == args
    assert not staged["admission_clarify"]
    assert not calls
    faq.match.assert_not_awaited()
    done = await invoke(graph, "yes")
    assert [(name, item["order_id"], item["reason"]) for name, item in calls] == [
        (intent, args["order_id"], args["reason"])
    ]
    assert not done["pending_confirmation"]


async def test_real_confirmation_before_a_request_does_both() -> None:
    # 可以 was read as a softener of the request after it. Both became one
    # span, so the approved refund stayed on the stack and did not run.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "退款 ORD1001，原因是损坏")
    assert staged["pending_confirmation"]["intent"] == "refund"
    result = await invoke(graph, "可以。另外帮我退货 ORD1002，原因是尺寸不合适")
    assert [(name, item["order_id"]) for name, item in calls] == [("refund", "ORD1001")]
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1002", "reason": "尺寸不合适"}
    assert not result["state_stack"]


async def test_real_advice_form_without_an_order_asks_for_the_order() -> None:
    # "这个订单" names no order. The write is still a request, so its missing
    # order is asked for; the FAQ lane answered without asking.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "这个订单应该退款，原因是损坏")
    assert result["pending_slots"] == ["order_id"]
    assert not result.get("pending_confirmation")
    assert not result.get("admission_clarify")
    assert not calls
    faq.match.assert_not_awaited()


async def test_real_pronoun_after_negated_clause_tracks_without_order_prompt() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "Do not refund order ORD1001; just track it")
    assert [(intent, args["order_id"]) for intent, args in calls] == [("track_shipping", "ORD1001")]
    assert not result["pending_slots"] and not result["state_stack"]


async def test_real_pronoun_target_reaches_the_agent_lane() -> None:
    # Task intents are served by the agent by default, and it sees only the
    # primary span. The order the pronoun refers to has to reach it in the
    # note; the slot pipeline alone resolving it left the default lane asking.
    from unittest.mock import AsyncMock, Mock

    from app.services.agent import AgentResult

    seen: dict[str, Any] = {}

    async def run_agent(**kwargs: Any) -> AgentResult:
        seen.update(kwargs)
        return AgentResult(response="Your order is on its way.")

    agent = Mock()
    agent.run = AsyncMock(side_effect=run_agent)
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector(), agent_service=agent)
    result = await invoke(graph, "Do not refund order ORD1001; just track it")
    assert seen["user_message"] == "just track it"
    assert "order_id=ORD1001" in seen["context_note"]
    assert result["filled_slots"] == {"order_id": "ORD1001"}
    assert not result["pending_slots"]
    assert not calls and not result.get("pending_confirmation")


async def test_real_queued_pronoun_request_keeps_target_across_confirmation() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "refund order ORD1001 because damaged; then track it")
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    done = await invoke(graph, "yes")
    assert [(intent, args["order_id"]) for intent, args in calls] == [
        ("refund", "ORD1001"),
        ("track_shipping", "ORD1001"),
    ]
    assert not done["pending_slots"] and not done["state_stack"]


async def test_real_pronoun_request_after_a_comma_then_keeps_its_target() -> None:
    # The comma used to merge both requests into one tracking frame: a read
    # ran and the refund was never staged.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "Track order ORD1001, then refund it because damaged")
    assert [(intent, args["order_id"]) for intent, args in calls] == [("track_shipping", "ORD1001")]
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    assert staged["pending_confirmation"]["args"]["reason"] == "damaged"
    done = await invoke(graph, "yes")
    assert [(intent, args["order_id"]) for intent, args in calls] == [
        ("track_shipping", "ORD1001"),
        ("refund", "ORD1001"),
    ]
    assert not done["pending_confirmation"] and not done["pending_slots"]
    assert not done["state_stack"]


async def test_real_ambiguous_pronoun_still_asks_for_the_order() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "Do not refund ORD1001 or ORD1002; just track it")
    assert not calls
    assert result["pending_slots"] == ["order_id"]


@pytest.mark.parametrize(
    "message",
    [
        "不退款 ORD1001，查一下到哪了",
        "不退款 ORD1001，只查一下到哪了",
        "不退款 ORD1001 了，查一下到哪了",
        "不退款 ORD1001，帮我查物流",
        "Don't refund order ORD1001, what is the shipping status",
    ],
)
async def test_real_read_without_a_target_takes_the_order_named_before_it(
    message: str,
) -> None:
    # The read asked for an order the customer had just named, in the clause
    # they refused. Whatever they answered then became the order.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, message)
    assert [(intent, args["order_id"]) for intent, args in calls] == [("track_shipping", "ORD1001")]
    assert not result["pending_slots"] and not result["state_stack"]


async def test_real_read_after_two_orders_still_asks_for_the_order() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "不退款 ORD1001 和 ORD1002，查一下到哪了")
    assert not calls
    assert result["pending_slots"] == ["order_id"]


async def test_real_queued_read_without_a_target_keeps_the_order_named_before_it() -> None:
    # The read comes second; its target is settled when it is queued.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "退款 ORD1001，原因是损坏，查一下到哪了")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "损坏"}
    assert not calls
    done = await invoke(graph, "yes")
    assert [(intent, args["order_id"]) for intent, args in calls] == [
        ("refund", "ORD1001"),
        ("track_shipping", "ORD1001"),
    ]
    assert not done["pending_slots"] and not done["state_stack"]


async def test_real_pronoun_never_takes_the_order_of_a_later_request() -> None:
    # ORD1002 is named after the pronoun and belongs to the tracking
    # request. Inheriting it staged a refund confirmation for that order.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "refund it because damaged; also track order ORD1002")
    assert not calls and not result.get("pending_confirmation")
    assert result["pending_slots"] == ["order_id"]


async def test_real_pronoun_keeps_the_earlier_order_when_a_later_request_names_another() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(
        graph, "Do not refund ORD1001; refund it because damaged; also track order ORD1002"
    )
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "damaged"}
    assert not calls
    done = await invoke(graph, "yes")
    assert [(intent, args["order_id"]) for intent, args in calls] == [
        ("refund", "ORD1001"),
        ("track_shipping", "ORD1002"),
    ]
    assert not done["pending_confirmation"] and not done["state_stack"]


async def test_real_negated_order_is_never_bound_into_a_write() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "Do not refund ORD1001; file a complaint about it")
    assert not calls and not result.get("pending_confirmation")
    assert "order_id" not in result["filled_slots"]


async def seed_active_task(
    filled_slots: dict[str, str], pending_slots: list[str]
) -> tuple[Any, list[tuple[str, dict[str, Any]]]]:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await graph.aupdate_state(
        {"configurable": {"thread_id": "queue"}},
        {
            "intent": "refund",
            "filled_slots": dict(filled_slots),
            "pending_slots": list(pending_slots),
            "task_executed": False,
        },
    )
    return graph, calls


async def test_real_slot_answer_never_inherits_a_negated_order() -> None:
    # The answer fragment borrows the refund intent; "it" may refer to another
    # order from earlier dialogue, so ORD1001 is never bound into the refund.
    graph, calls = await seed_active_task({}, ["order_id"])
    result = await invoke(graph, "Do not refund ORD1001; it is the one that arrived broken")
    assert not calls and not result.get("pending_confirmation")
    assert "order_id" not in result["filled_slots"]


async def test_real_slot_answer_keeps_the_active_order_as_the_write_target() -> None:
    graph, calls = await seed_active_task({"order_id": "ORD1002"}, ["reason"])
    staged = await invoke(graph, "Do not refund ORD1001; it arrived broken")
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1002"
    assert not calls


async def test_real_new_pronominal_refund_suspends_the_other_refund() -> None:
    # The refund is detected from this message, so its pronoun resolves to
    # ORD1001; the unfinished ORD1002 refund keeps its own target.
    graph, calls = await seed_active_task({"order_id": "ORD1002"}, ["reason"])
    staged = await invoke(graph, "Do not refund ORD1001; refund it because damaged")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "damaged"}
    assert not calls
    suspended = [
        item for item in staged["state_stack"] if item.get("queued_from") != "multi_intent"
    ]
    assert [
        (item["intent"], item["filled_slots"], item["pending_slots"]) for item in suspended
    ] == [("refund", {"order_id": "ORD1002"}, ["reason"])]


async def test_real_active_refund_keeps_its_order_when_a_later_request_names_another() -> None:
    # The refund in progress is for ORD1001. ORD1002 is named after the
    # pronoun and belongs to the tracking request; taking it as the refund's
    # new target staged the wrong order and the tracking never ran.
    graph, calls = await seed_active_task({"order_id": "ORD1001"}, ["reason"])
    staged = await invoke(graph, "refund it because damaged; also track order ORD1002")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "damaged"}
    assert not calls
    done = await invoke(graph, "yes")
    assert [(intent, args["order_id"]) for intent, args in calls] == [
        ("refund", "ORD1001"),
        ("track_shipping", "ORD1002"),
    ]
    assert not done["pending_confirmation"] and not done["state_stack"]


async def test_real_detected_pronominal_refund_completes_an_orderless_refund() -> None:
    # Confirmation still shows the resolved target before anything executes.
    graph, calls = await seed_active_task({}, ["order_id"])
    staged = await invoke(graph, "Do not refund ORD1001; refund it because damaged")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "damaged"}
    assert not calls


async def test_real_cancel_discards_second_write() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(
        graph,
        "refund order ORD1001 because damaged; return order ORD1002 because defective",
    )
    result = await invoke(graph, "cancel")
    assert not result["pending_confirmation"]
    await invoke(graph, "yes")
    assert not calls


@pytest.mark.parametrize(
    "query",
    [
        "Do not refund order ORD1001; refund order ORD1002 because damaged",
        'He said "refund order ORD1001"; refund order ORD1002 because damaged',
        "Refund order ORD1001, actually refund order ORD1002 because damaged",
    ],
)
async def test_filtered_clause_cannot_supply_another_order(query: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, query)
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1002"
    assert staged["message"] == query
    assert not calls


async def test_new_order_does_not_complete_old_refund() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await graph.aupdate_state(
        {"configurable": {"thread_id": "queue"}},
        {
            "intent": "refund",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": ["reason"],
            "task_executed": False,
        },
    )
    staged = await invoke(
        graph, "refund order ORD1002 because damaged; what is your return policy?"
    )
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1002"
    assert not calls
    await invoke(graph, "yes")
    assert [args["order_id"] for _, args in calls] == ["ORD1002"]


@pytest.mark.parametrize(
    "query",
    [
        "I am not asking for a refund for ORD1001 because damaged; what is your policy?",
        "Refund order ORD1001 because damaged unless it has shipped; what is your policy?",
        "What does refund order mean?",
    ],
)
async def test_nonrequest_text_never_stages_a_write(query: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert not result.get("pending_confirmation")
    assert not calls


async def test_direct_knowledge_secondary_is_not_lost() -> None:
    graph, _, faq, llm = setup_graph(
        ("faq", "What is your policy?"), ("general_knowledge", "What is gravity?")
    )
    result = await invoke(graph)
    faq.match.assert_awaited_once_with("What is your policy?")
    llm.generate.assert_awaited_once()
    assert "What is gravity?" in str(llm.generate.await_args)
    assert "FAQ answer:" in result["response"]
    assert not result["state_stack"]


async def test_expiry_terminates_chain_before_unrelated_faq() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(
        graph, "refund order ORD1001 because damaged; return order ORD1002 because defective"
    )
    expired = dict(staged["pending_confirmation"])
    expired["staged_at"] = time.time() - 9999999
    await graph.aupdate_state(
        {"configurable": {"thread_id": "queue"}}, {"pending_confirmation": expired}
    )
    result = await invoke(graph, "yes")
    assert not result["pending_confirmation"]
    assert not result["active_request_id"]
    assert not [item for item in result["state_stack"] if item.get("queued_from") == "multi_intent"]
    unrelated = await invoke(graph, "what is your return policy?")
    assert not unrelated["pending_confirmation"]
    assert not calls


async def test_real_shared_verb_two_orders_both_confirmed() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "Refund orders ORD1001 and ORD1002 because damaged")
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    second = await invoke(graph, "yes")
    assert second["pending_confirmation"]["args"]["order_id"] == "ORD1002"
    done = await invoke(graph, "yes")
    assert [args["order_id"] for _, args in calls] == ["ORD1001", "ORD1002"]
    assert not done["pending_confirmation"] and not done["state_stack"]


async def test_real_historical_plus_policy_answers_policy_without_task() -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(
        graph,
        "I already returned order ORD1001 because damaged; what is your return policy?",
    )
    assert not result.get("pending_confirmation")
    assert not calls
    assert result["intent"] == "policy"


async def test_real_pure_history_asks_clarification_instead_of_staging() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "I already returned order ORD1001 because damaged.")
    assert not result.get("pending_confirmation")
    assert not calls
    assert "check its status" in result["response"] or "查询" in result["response"]


async def test_real_alternative_consultation_never_stages_a_write() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "Should I return or refund order ORD1001 because damaged?")
    assert not result.get("pending_confirmation")
    assert not calls
    assert result["intent"] not in {"refund", "return"}
    assert result["admission_clarify"]


async def test_real_conditional_write_offers_verification_first() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    assert not result.get("pending_confirmation")
    assert not calls
    assert "verify" in result["response"] or "核实" in result["response"]


@pytest.mark.parametrize(
    "query",
    [
        "If it is damaged. Refund order ORD1001 because defective",
        "如果 ORD1001 坏了，然后请退款 ORD1001，原因是损坏",
        "如果 ORD1001 坏了。退货 ORD1001，原因是损坏",
    ],
)
async def test_real_consequent_after_a_sentence_end_waits_for_verification(
    query: str,
) -> None:
    # The same message with a period or a standalone conjunction in place of
    # the comma used to stage the write on the first turn and execute it next.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    assert not calls
    assert "verify" in result["response"] or "核实" in result["response"]
    # Only the read-only check runs, and only once the customer agrees to it.
    result = await invoke(graph, "yes")
    assert not result.get("pending_confirmation")
    assert [(name, args.get("order_id")) for name, args in calls] == [("query_order", "ORD1001")]
    result = await invoke(graph, "yes")
    assert not result.get("pending_confirmation")
    assert len(calls) == 1


async def test_real_condition_keeps_one_clause_and_the_next_request() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "如果 ORD1001 坏了。退款 ORD1001。查一下 ORD1002 到哪了")
    # The read runs at once; the conditional write waits for verification.
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", "ORD1002")]
    assert result["admission_clarify"]
    assert not result.get("pending_confirmation")
    result = await invoke(graph, "yes")
    assert [(name, args.get("order_id")) for name, args in calls] == [
        ("track_shipping", "ORD1002"),
        ("query_order", "ORD1001"),
    ]
    assert not result.get("pending_confirmation")


async def test_real_read_for_another_order_is_not_the_consequent() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "如果 ORD1002 坏了。查一下 ORD1001 到哪了")
    # The read names ORD1001; the condition names ORD1002. Keeping them apart
    # is what binds the read to the order the customer asked about.
    assert [(name, args.get("order_id")) for name, args in calls] == [("track_shipping", "ORD1001")]
    assert not result.get("admission_clarify")


@pytest.mark.parametrize(
    "query,intent,args",
    [
        (
            "Not sure if it is damaged. Refund order ORD1001 because damaged",
            "refund",
            {"order_id": "ORD1001", "reason": "damaged"},
        ),
        (
            "要是能早点到就好了。退款 ORD1001，原因是到货太慢",
            "refund",
            {"order_id": "ORD1001", "reason": "到货太慢"},
        ),
    ],
)
async def test_real_request_after_a_complete_clause_is_not_made_conditional(
    query: str, intent: str, args: dict[str, str]
) -> None:
    # The condition belongs to the statement before the full stop. Holding
    # the request back for a status check dropped it after the customer's
    # "yes": nothing was staged and nothing ran beyond the read.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, query)
    assert staged["pending_confirmation"]["intent"] == intent
    assert staged["pending_confirmation"]["args"] == args
    assert not staged["admission_clarify"]
    assert not calls
    done = await invoke(graph, "yes")
    assert [(name, item["order_id"], item["reason"]) for name, item in calls] == [
        (intent, args["order_id"], args["reason"])
    ]
    assert not done["pending_confirmation"]


async def test_real_llm_outage_historical_never_stages_a_degraded_write() -> None:
    from unittest.mock import AsyncMock, Mock

    from app.core.exceptions import ExternalServiceError
    from app.services.intent.hybrid import HybridIntentDetector
    from app.services.intent.llm_based import LLMIntentDetector

    service = Mock(spec=["generate"])
    service.generate = AsyncMock(
        side_effect=ExternalServiceError(service="llm", message="simulated outage")
    )
    detector = HybridIntentDetector(
        RuleBasedIntentDetector(), LLMIntentDetector(service), confidence_threshold=0.7
    )
    graph, calls, _, _ = setup_graph(intent_detector=detector)
    result = await invoke(
        graph,
        "I already returned order ORD1001 because damaged; what is your return policy?",
    )
    assert not result.get("pending_confirmation")
    assert not calls


async def test_real_llm_outage_explicit_imperative_refund_still_stages() -> None:
    from unittest.mock import AsyncMock, Mock

    from app.core.exceptions import ExternalServiceError
    from app.services.intent.hybrid import HybridIntentDetector
    from app.services.intent.llm_based import LLMIntentDetector

    service = Mock(spec=["generate"])
    service.generate = AsyncMock(
        side_effect=ExternalServiceError(service="llm", message="simulated outage")
    )
    detector = HybridIntentDetector(
        RuleBasedIntentDetector(), LLMIntentDetector(service), confidence_threshold=0.7
    )
    graph, calls, _, _ = setup_graph(intent_detector=detector)
    staged = await invoke(graph, "Please refund order ORD1001 because damaged")
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    await invoke(graph, "yes")
    assert [args["order_id"] for _, args in calls] == ["ORD1001"]


async def test_real_llm_outage_vague_write_demands_restatement() -> None:
    from unittest.mock import AsyncMock, Mock

    from app.core.exceptions import ExternalServiceError
    from app.services.intent.hybrid import HybridIntentDetector
    from app.services.intent.llm_based import LLMIntentDetector

    service = Mock(spec=["generate"])
    service.generate = AsyncMock(
        side_effect=ExternalServiceError(service="llm", message="simulated outage")
    )
    detector = HybridIntentDetector(
        RuleBasedIntentDetector(), LLMIntentDetector(service), confidence_threshold=0.7
    )
    graph, calls, _, _ = setup_graph(intent_detector=detector)
    result = await invoke(graph, "a refund for ORD1001 would be great")
    assert not result.get("pending_confirmation")
    assert not calls
    assert "restate" in result["response"] or "重述" in result["response"]


async def test_real_refused_write_is_never_staged() -> None:
    # It asked for the reason on the first turn, and the answer staged the write.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "不退款 ORD1001，原因是损坏")
    assert not result.get("pending_slots") and not result.get("pending_confirmation")
    assert not calls
    answered = await invoke(graph, "损坏")
    assert not answered.get("pending_confirmation") and not calls


@pytest.mark.parametrize("query", ["不是退款，是退货状态", "如果 ORD1001 坏了，不是退款，是换货"])
async def test_real_disavowed_write_without_a_request_is_never_staged(query: str) -> None:
    # The disavowed write was staged and asked for its order and reason.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    assert not result.get("pending_slots") and not result.get("pending_confirmation")
    assert not calls


@pytest.mark.parametrize(
    ("query", "intent", "args"),
    [
        (
            "不退货，退款 ORD1001，原因是尺寸不合适",
            "refund",
            {"order_id": "ORD1001", "reason": "尺寸不合适"},
        ),
        (
            "不申请换货，我要退货 ORD1001，原因是瑕疵",
            "return",
            {"order_id": "ORD1001", "reason": "瑕疵"},
        ),
        (
            "不满意，不换了，退款 ORD1001，原因是尺寸不合适",
            "refund",
            {"order_id": "ORD1001", "reason": "尺寸不合适"},
        ),
        (
            "I do not want to exchange it, return order ORD1001 because damaged",
            "return",
            {"order_id": "ORD1001", "reason": "damaged"},
        ),
        (
            "不是退款，是退货 ORD1001，原因是尺寸不合适",
            "return",
            {"order_id": "ORD1001", "reason": "尺寸不合适"},
        ),
        # Nothing but a space, or nothing at all, separates the two.
        (
            "不换货退款 ORD1001，原因是损坏",
            "refund",
            {"order_id": "ORD1001", "reason": "损坏"},
        ),
        (
            "不换货我要退款 ORD1001，原因是损坏",
            "refund",
            {"order_id": "ORD1001", "reason": "损坏"},
        ),
        (
            "不换货只想退货 ORD1001，原因是尺寸不合适",
            "return",
            {"order_id": "ORD1001", "reason": "尺寸不合适"},
        ),
        (
            "不换货了退款 ORD1001，原因是损坏",
            "refund",
            {"order_id": "ORD1001", "reason": "损坏"},
        ),
        # One span held both writes, and the first one was staged.
        (
            "不退款退货 ORD1001，原因是尺寸不合适",
            "return",
            {"order_id": "ORD1001", "reason": "尺寸不合适"},
        ),
    ],
)
async def test_real_request_after_a_refused_write_runs(
    query: str, intent: str, args: dict[str, str]
) -> None:
    # The refused write asked for its own slots, or the whole message was
    # unknown: the request after it waited behind it or was lost.
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, query)
    assert (staged.get("pending_confirmation") or {}).get("intent") == intent
    assert (staged.get("pending_confirmation") or {}).get("args") == args
    assert not staged.get("pending_slots") and not calls
    done = await invoke(graph, "yes")
    assert [(name, item["order_id"], item["reason"]) for name, item in calls] == [
        (intent, args["order_id"], args["reason"])
    ]
    assert not done["pending_confirmation"]


@pytest.mark.parametrize("query", ["不退款怎么办", "商家不退款怎么办", "不退款，退货政策是什么"])
async def test_real_advice_after_a_refused_write_is_answered(query: str) -> None:
    # The last form asked for the refund's order and reason first.
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, query)
    faq.match.assert_awaited()
    assert not result.get("pending_slots") and not result.get("pending_confirmation")
    assert not calls


@pytest.mark.parametrize(
    "query",
    [
        "这个系统用知识图谱吗? 比如我想退货上周买的外套",
        "Does this assistant use a knowledge graph? For example I want to return a jacket I purchased last week",
    ],
)
async def test_real_example_inside_a_question_is_not_a_write_request(query: str) -> None:
    # The example illustrates the question; it is not a request of its own.
    # Read as an action, it reached admission as a second request whenever
    # the rule verdict stood (LLM leg down or not stronger than the rules).
    result = await RuleBasedIntentDetector().detect_multi(query)
    labels = [result.primary.intent.value, *(item.intent.value for item in result.co_detected)]
    assert labels == ["faq"]
    assert (result.primary_query or query) == query


@pytest.mark.parametrize(
    "query, expected",
    [
        # Beside a task request the example is an informational frame of its own.
        (
            "查一下 ORD1001，比如我想退货",
            [("query_order", "查一下 ORD1001"), ("faq", "比如我想退货")],
        ),
        # After a request, an example that states no request names its object.
        ("我想退货，比如昨天买的那双鞋", [("return", "我想退货，比如昨天买的那双鞋")]),
    ],
)
async def test_real_example_beside_a_request(query: str, expected: list[tuple[str, str]]) -> None:
    result = await RuleBasedIntentDetector().detect_multi(query)
    assert (result.primary.intent.value, result.primary_query or query) == expected[0]
    assert [(item.intent.value, item.query) for item in result.co_detected] == expected[1:]
    example = [item for item in result.co_detected if item.query.startswith("比如")]
    assert [item.speech_act for item in example] == ["informational"] * len(example)


@pytest.mark.parametrize(
    "query",
    [
        "这个系统用知识图谱吗? 比如我想退货上周买的外套",
        "Does this assistant use a knowledge graph? For example I want to return a jacket I purchased last week",
    ],
)
async def test_real_example_inside_a_question_never_stages_the_write_on_rule_fallback(
    query: str,
) -> None:
    from unittest.mock import AsyncMock, Mock

    from app.core.exceptions import ExternalServiceError
    from app.services.intent.hybrid import HybridIntentDetector

    rule = RuleBasedIntentDetector()
    llm = Mock()
    llm.detect_multi = AsyncMock(side_effect=ExternalServiceError(service="llm", message="outage"))
    detector = HybridIntentDetector(rule, llm, confidence_threshold=0.7)
    graph, calls, _, _ = setup_graph(intent_detector=detector)
    result = await invoke(graph, query)
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("state_stack")


async def test_real_example_marker_does_not_suppress_a_real_request() -> None:
    # The marker opens the example, not the request that follows it.
    result = await RuleBasedIntentDetector().detect_multi("我想退货，另外查一下订单")
    assert result.primary.intent.value == "return" and result.speech_act == "action"
    assert [item.intent.value for item in result.co_detected] == ["query_order"]
