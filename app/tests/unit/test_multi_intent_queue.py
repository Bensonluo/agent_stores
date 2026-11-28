"""Serial request queue invariants, independent of classifier implementation."""

from typing import Any

import pytest

from app.models.enums.intent import Intent
from app.services.dialogue.multi_intent import (
    acknowledged_history_question,
    acknowledged_task_policy,
    acknowledgement_only,
    acknowledgement_rest,
    acknowledgement_words_only,
    admit_request,
    answers_reason_prompt,
    asks_task_policy,
    asks_to_cancel,
    bind_frame_order,
    cancel_command,
    cancel_frame_with_rest,
    decline_only,
    denies_cancel,
    discard_queue,
    enqueue_requests,
    inherited_order_id,
    leading_control,
    opens_with_acknowledgement,
    order_answer_only,
    policy_question_text,
    pop_queued,
    pop_resumable_frame,
    queue_requests_with_cancel,
    reason_answer_words,
    states_no_answer,
    states_only_history,
    states_refusal,
    strip_denied_cancel,
    trailing_control,
)
from app.services.dialogue.state import DialogueState, begin_turn
from app.services.intent.base import CoDetectedIntent, IntentDetection, IntentResult
from app.services.intent.multi_intent import WAYS_OF_ASKING, opens_lookup, states_request
from app.services.slot_filling.slot_types import names_an_order_alone


def detection(
    primary: str = "query_order",
    query: str = "query order ORD1001",
    *others: tuple[str, str, float],
) -> IntentDetection:
    return IntentDetection(
        primary=IntentResult(Intent(primary), 0.9),
        primary_query=query,
        co_detected=[
            CoDetectedIntent(intent=Intent(intent), confidence=score, query=text)
            for intent, text, score in others
        ],
    )


def test_same_intent_requests_have_distinct_identity_and_fifo_queries() -> None:
    interrupted = {"intent": "refund", "filled_slots": {"order_id": "OLD"}}
    updates = enqueue_requests(
        {"message": "compound", "state_stack": [interrupted]},
        detection(
            "query_order",
            "query order ORD1001",
            ("query_order", "query order ORD1002", 0.1),
            ("query_order", "query order ORD1003", 0.99),
        ),
    )
    stack = updates["state_stack"]
    assert len({item["request_id"] for item in stack[1:]}) == 2
    first, remaining = pop_queued(stack)
    second, remaining = pop_queued(remaining)
    assert first is not None and second is not None
    assert [first["query"], second["query"]] == ["query order ORD1002", "query order ORD1003"]
    assert first["filled_slots"] == second["filled_slots"] == {}
    first["filled_slots"]["order_id"] = "changed"
    assert not second["filled_slots"]
    assert remaining == [interrupted]


def test_capacity_is_explicit_and_counts_requests_not_intent_kinds() -> None:
    updates = enqueue_requests(
        {"message": "compound"},
        detection(
            "faq",
            "first?",
            ("faq", "second?", 0.9),
            ("faq", "third?", 0.8),
            ("faq", "fourth?", 0.7),
        ),
    )
    assert len(updates["state_stack"]) == 2
    assert updates["multi_intent_overflow"] == ["fourth?"]


def test_queue_discard_preserves_interruption_stack() -> None:
    interrupted = {"intent": "refund"}
    assert discard_queue({"state_stack": [interrupted, {"queued_from": "multi_intent"}]}) == {
        "state_stack": [interrupted]
    }


def test_pop_resumable_frame_skips_queued_entries() -> None:
    interrupted = {"intent": "complaint", "filled_slots": {"order_id": "ORD1001"}}
    stack: list[dict[str, Any]] = [
        {"intent": "query_order", "queued_from": "multi_intent", "query": "q1"},
        interrupted,
        {"intent": "track_shipping", "queued_from": "multi_intent", "query": "q2"},
    ]
    frame, remaining = pop_resumable_frame(stack)
    assert frame is interrupted
    assert all(item.get("queued_from") == "multi_intent" for item in remaining)
    assert len(remaining) == 2


def test_pop_resumable_frame_never_consumes_queue_only_stack() -> None:
    stack = [
        {"intent": "query_order", "queued_from": "multi_intent", "query": "q1"},
        {"intent": "track_shipping", "queued_from": "multi_intent", "query": "q2"},
    ]
    frame, remaining = pop_resumable_frame(stack)
    assert frame is None
    assert remaining == stack


@pytest.mark.parametrize(
    "intent,span,original,expected",
    [
        # A pronoun resolves to the one order named elsewhere in the message.
        (
            "track_shipping",
            "just track it",
            "Do not refund order ORD1001; just track it",
            "ORD1001",
        ),
        (
            "query_order",
            "what is the status of that one",
            "I do not want a refund for ORD1001. what is the status of that one",
            "ORD1001",
        ),
        (
            "refund",
            "refund it because damaged",
            "I do not want to return ORD1001; refund it because damaged",
            "ORD1001",
        ),
        (
            "track_shipping",
            "what is its status",
            "Do not cancel order ORD1001; what is its status",
            "ORD1001",
        ),
        ("track_shipping", "查一下它到哪了", "不要退款 ORD1001，查一下它到哪了", "ORD1001"),
        ("query_order", "查一下这个订单", "先不退款 ORD1001，查一下这个订单", "ORD1001"),
        # The order named inside the request's own span always wins.
        (
            "track_shipping",
            "track it and ORD1002",
            "Do not refund ORD1001; track it and ORD1002",
            "",
        ),
        # No pronoun in a write: nothing refers back, so the order is still
        # asked about.
        ("refund", "退款，原因是损坏", "不要退款 ORD1001，退款，原因是损坏", ""),
        # Two named orders are ambiguous; a pronoun never picks one of them.
        (
            "track_shipping",
            "just track it",
            "Do not refund ORD1001 or ORD1002; just track it",
            "",
        ),
        # No order is named anywhere in the message.
        ("track_shipping", "just track it", "leave it; just track it", ""),
        # Only order-scoped tasks own a target.
        (
            "complaint",
            "file a complaint about it",
            "Do not refund ORD1001; file a complaint about it",
            "",
        ),
        # A plural pronoun names several targets and stays ambiguous.
        ("track_shipping", "track them", "Do not refund ORD1001; track them", ""),
        # The Chinese plural 它们 is ambiguous in the same way.
        ("track_shipping", "查一下它们到哪了", "不要退款 ORD1001，查一下它们到哪了", ""),
        # 其它 ("other") contains 它 but names no referent of its own.
        ("track_shipping", "查一下其它订单", "不要退款 ORD1001，查一下其它订单", ""),
        # A quoted pronoun is reported speech, not the customer's own reference.
        ("track_shipping", 'he wrote "track it"', 'Do not refund ORD1001; he wrote "track it"', ""),
        # A legacy single-span turn has no other clause to inherit from.
        ("refund", "refund it because damaged", "refund it because damaged", ""),
        # A pronoun refers back. An order named after it belongs to the
        # request that names it, so the refund's own order stays open.
        (
            "refund",
            "refund it because damaged",
            "refund it because damaged; also track order ORD1002",
            "",
        ),
        ("track_shipping", "查一下它到哪了", "查一下它到哪了，不要退款 ORD1001", ""),
        # An earlier clause's order is the antecedent, even when a later
        # request names another order.
        (
            "refund",
            "refund it because damaged",
            "Do not refund ORD1001; refund it because damaged; also track order ORD1002",
            "ORD1001",
        ),
        (
            "refund",
            "refund it because damaged",
            "track order ORD1002; refund it because damaged",
            "ORD1002",
        ),
        # 它俩 names several targets, and the 它 inside 吉它 ("guitar") is no
        # pronoun at all.
        ("track_shipping", "查一下它俩到哪了", "不要退款 ORD1001，查一下它俩到哪了", ""),
        ("return", "吉它坏了，退货", "不要退款 ORD1001，吉它坏了，退货", ""),
    ],
)
def test_pronominal_target_binds_only_the_single_order_named_before_it(
    intent: str, span: str, original: str, expected: str
) -> None:
    assert inherited_order_id(intent, span, original) == expected


@pytest.mark.parametrize(
    ("intent", "span", "original", "expected"),
    [
        # A read may leave its target out ("查一下到哪了"). It then refers to
        # the one order named before it, as a pronoun would.
        ("track_shipping", "查一下到哪了", "不退款 ORD1001，查一下到哪了", "ORD1001"),
        ("track_shipping", "帮我查物流", "不退款 ORD1001，帮我查物流", "ORD1001"),
        (
            "track_shipping",
            "what is the shipping status",
            "Don't refund order ORD1001, what is the shipping status",
            "ORD1001",
        ),
        ("query_order", "查一下进度", "退款 ORD1001，查一下进度", "ORD1001"),
        # A bare verb leaves its target out in the same way.
        ("track_shipping", "just track", "Do not refund order ORD1001; just track", "ORD1001"),
        # Two orders before it: the order is asked about, never guessed.
        ("track_shipping", "查一下到哪了", "不退款 ORD1001 和 ORD1002，查一下到哪了", ""),
        # The order comes after it and belongs to another request.
        ("track_shipping", "查一下到哪了", "查一下到哪了，不退款 ORD1001", ""),
        # Words that point elsewhere, or name several targets.
        ("track_shipping", "查一下其它订单", "不要退款 ORD1001，查一下其它订单", ""),
        ("track_shipping", "track them", "Do not refund ORD1001; track them", ""),
        ("track_shipping", "查一下所有订单", "不要退款 ORD1001，查一下所有订单", ""),
        # Only a read leaves its target out; a write still needs its pronoun.
        ("refund", "退款，原因是损坏", "不退款 ORD1001，退款，原因是损坏", ""),
        # No read cue outside the quotes: reported speech.
        ("track_shipping", 'he wrote "track it"', 'Do not refund ORD1001; he wrote "track it"', ""),
    ],
)
def test_read_without_a_target_takes_the_order_named_before_it(
    intent: str, span: str, original: str, expected: str
) -> None:
    assert inherited_order_id(intent, span, original) == expected


def test_queued_request_keeps_the_resolved_target_of_its_pronoun() -> None:
    message = "refund order ORD1001 because damaged; then track it"
    updates = enqueue_requests(
        {"message": message},
        detection(
            "refund",
            "refund order ORD1001 because damaged",
            ("track_shipping", "then track it", 0.9),
        ),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["filled_slots"] == {"order_id": "ORD1001"}


def test_queued_request_without_a_resolvable_target_starts_empty() -> None:
    message = "Do not refund ORD1001 or ORD1002; track it, then track ORD1003"
    updates = enqueue_requests(
        {"message": message},
        detection("track_shipping", "track it", ("track_shipping", "then track ORD1003", 0.9)),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["filled_slots"] == {}


def test_queued_clarification_frame_carries_no_target() -> None:
    message = "query order ORD1002; and if it is damaged, refund it"
    updates = enqueue_requests(
        {"message": message},
        IntentDetection(
            primary=IntentResult(Intent.QUERY_ORDER, 0.9),
            primary_query="query order ORD1002",
            co_detected=[
                CoDetectedIntent(
                    intent=Intent.REFUND,
                    confidence=0.9,
                    query="and if it is damaged, refund it",
                    speech_act="conditional",
                )
            ],
        ),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["admission_verdict"] == "clarify_condition"
    assert queued["filled_slots"] == {}


def frame_state(detected: str, original: str) -> DialogueState:
    """State of a frame whose detection names ``detected`` (empty: no detection)."""
    return {
        "request_detection": {"intent": detected} if detected else {},
        "multi_intent_original_message": original,
    }


def test_slot_answer_borrowing_a_task_intent_inherits_nothing() -> None:
    original = "Do not refund ORD1001; it is the one that arrived broken"
    state = frame_state("unknown", original)
    span = "it is the one that arrived broken"
    assert bind_frame_order(state, "refund", span, {}) == {}


def test_detected_request_inherits_its_pronoun_through_the_frame() -> None:
    original = "Do not refund ORD1001; just track it"
    state = frame_state("track_shipping", original)
    assert bind_frame_order(state, "track_shipping", "just track it", {}) == {"order_id": "ORD1001"}


def test_dispatched_queue_frame_inherits_nothing_from_the_dispatch_turn() -> None:
    # The entry's target was settled when it was enqueued. The message of the
    # turn that dispatches it may name an order, but that order answers
    # another request.
    state = frame_state("", "ORD1005")
    span = "then refund it because damaged"
    assert bind_frame_order(state, "refund", span, {}) == {}


def test_order_named_only_by_a_later_request_is_not_inherited() -> None:
    # ORD1002 comes after the pronoun and belongs to the tracking request.
    # Taking it staged a refund confirmation for that request's order.
    original = "refund it because damaged; also track order ORD1002"
    state = frame_state("refund", original)
    assert bind_frame_order(state, "refund", "refund it because damaged", {}) == {}


def test_queued_pronoun_preceding_its_only_order_starts_empty() -> None:
    message = "refund it because damaged; track it, then query order ORD1002"
    updates = enqueue_requests(
        {"message": message},
        detection(
            "refund",
            "refund it because damaged",
            ("track_shipping", "track it", 0.9),
            ("query_order", "then query order ORD1002", 0.9),
        ),
    )
    queued, _ = pop_queued(updates["state_stack"])
    assert queued is not None
    assert queued["filled_slots"] == {}


def test_slot_the_frame_already_holds_wins_over_inheritance() -> None:
    original = "Do not refund ORD1001; refund it because damaged"
    state = frame_state("refund", original)
    held = {"order_id": "ORD1009", "reason": "damaged"}
    assert bind_frame_order(state, "refund", "refund it because damaged", dict(held)) == held


@pytest.mark.parametrize(
    "turn",
    [
        "确认",
        "确认吧",
        "确认，谢谢",
        "确认，谢谢你",
        "谢谢你，确认",
        "是的，确认",
        "好的，执行",
        "确认！",
        "yes",
        "yes please",
        "confirm",
        "confirmed",
        "yes, go ahead",
        "okay okay",
        "嗯嗯",
    ],
)
def test_acknowledgement_words_alone_are_an_acknowledgement(turn: str) -> None:
    assert acknowledgement_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "好的，取消",
        "yes, cancel",
        "好的，我再想想",
        "确认，等一下",
        "好的，取消成功了吗",
        "确认？",
        "yes, cancel ORD1001 and refund ORD1002 because damaged",
        "取消",
        "",
    ],
)
def test_acknowledgement_with_other_words_is_not_one(turn: str) -> None:
    assert not acknowledgement_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # The words that ask to go on, to begin, or to move on.
        "continue",
        "Continue.",
        "go on",
        "carry on",
        "keep going",
        "move on",
        "resume",
        "please continue",
        "continue please",
        "proceed",
        "go ahead",
        "on with it",
        "get on with it",
        "next",
        "skip",
        "please begin",
        "please start",
        # Politeness alone.
        "please",
        "do it",
        "thank you",
        "麻烦了",
        "谢谢",
        # The bare word with the question mark asks a repeat and states as little.
        "please?",
        "thanks?",
        "continue?",
        "好的？",
        "是的？",
        "ok?",
        "yes?",
        # With an acknowledgement before them.
        "yes, continue",
        "ok, go on",
    ],
)
def test_go_on_and_politeness_words_alone_answer_nothing(turn: str) -> None:
    assert acknowledgement_words_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "",
        # A question is never one.
        "can I continue?",
        "please tell me the reason?",
        "请问可以继续吗",
        # Words that say something.
        "continue waiting for the part",
        "I want to continue with the return",
        "the parcel did not arrive, please go on",
        "ORD1001 坏了",
        "damaged",
        "请尽快处理",
        # A refusal, a decline and a control word are read by their own rules.
        "no",
        "no, continue",
        "不用了",
        "取消",
        "cancel",
    ],
)
def test_turn_that_says_more_than_go_on_words_is_not_one(turn: str) -> None:
    assert not acknowledgement_words_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "yes, cancel",
        "确认，取消",
        "好的 取消吧",
        "取消，确认",
        "好的，算了",
        "是的，不办了",
        "yes, please cancel it",
        "不用了，取消",
        "yes, cancel it and refund ORD1002 because damaged",
    ],
)
def test_cancel_command_is_found_as_a_clause_of_its_own(turn: str) -> None:
    assert cancel_command(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "好的，不取消",
        "yes, don't cancel",
        "yes, do not cancel",
        "yes, never cancel it",
        "确认",
        "yes",
        "“取消”是什么意思",
        "okay, the cancellation failed",
        "好的取消",
    ],
)
def test_words_that_are_not_the_cancel_command(turn: str) -> None:
    assert not cancel_command(turn)


@pytest.mark.parametrize(
    ("act", "verdict"),
    [
        ("action", "task"),
        ("historical", "clarify_history"),
        ("informational", "knowledge"),
        ("conditional", "clarify_condition"),
        ("alternative", "clarify_alternative"),
    ],
)
def test_only_a_current_action_confirmation_is_a_task(act: str, verdict: str) -> None:
    assert admit_request("confirm", act, "好的，取消成功了吗") == verdict


@pytest.mark.parametrize(
    ("turn", "rest"),
    [
        ("确认吧", ""),
        ("确认；然后 查一下 ORD1002 到哪了", "查一下 ord1002 到哪了"),
        ("好的。取消成功了吗", "取消成功了吗"),
        ("好的，我再想想", "我再想想"),
    ],
)
def test_words_after_a_leading_acknowledgement(turn: str, rest: str) -> None:
    assert acknowledgement_rest(turn) == rest


@pytest.mark.parametrize(
    ("turn", "question"),
    [
        ("好的。取消成功了吗", "取消成功了吗"),
        ("是的。退款到账了吗 ORD1001", "退款到账了吗 ord1001"),
        ("好的。我再想想", ""),
        ("好的。查一下 ORD1002 到哪了", ""),
    ],
)
def test_history_question_after_an_acknowledgement(turn: str, question: str) -> None:
    assert acknowledged_history_question(turn) == question


@pytest.mark.parametrize(
    ("turn", "rest"),
    [
        ("；然后 ", ""),
        ("。我再想想。然后 ", "我再想想 然后"),
        ("。退款到账了吗？", "退款到账了吗？"),
        ("", ""),
    ],
)
def test_words_left_after_the_spans_are_removed(turn: str, rest: str) -> None:
    assert acknowledgement_rest(turn) == rest


@pytest.mark.parametrize(
    "turn",
    [
        "不用了",
        "不要了",
        "不退了",
        "不退款了",
        "不要退款了",
        "不退货了",
        "不换了",
        "不需要了",
        "不办了",
        "不用",
        "不了",
        "确认，不用了",
        "取消，不用了",
        "不用了，取消",
        "确认，不要了",
        "算了，不退了",
        "不用了，谢谢",
        "谢谢，不用了",
        "还是不用了",
        "那算了",
        "还是算了吧",
        "暂时不用了",
        "先不用了",
        "不，不用了",
        "不是，算了",
        "取消吧",
        "cancel",
        "never mind",
        "forget it",
        "yes, forget it",
        "cancel it, thanks",
        # English words of the same kind: "no longer need it".
        "no longer need it",
        "I no longer need it",
        "I don't need it anymore",
        "do not need it anymore",
        "I don't want it anymore",
        "no longer need it, thanks",
        "forget about it",
        "not anymore",
        # A subject or an intensifier before the words changes nothing.
        "我不用了",
        "我不要了",
        "我不需要了",
        "我不想要了",
        "我不要退款了",
        "我不申请了",
        "我不退了",
        "真的不要了",
        "真的不用了",
        "真的不退了",
        "我真的不需要了",
        "那我不要了",
        "谢谢，我不用了",
        # English declines outside the first list: "stop", "nevermind".
        "nevermind",
        "no longer",
        "stop",
        "don't bother",
        "leave it",
        "scratch that",
        "I changed my mind",
        # An acknowledgement may introduce them.
        "yes, no longer need it",
        "yes, forget about it",
        "yes, I don't need it anymore",
        "sure, stop",
        # A sentence end changes nothing.
        "I changed my mind.",
        "stop.",
        "Stop!",
        "yes. stop",
        "Yes. Stop.",
        # Another subject, and an object after the words.
        "we don't need it anymore",
        "stop it",
        "never mind that",
        # A lead between the subject and the word.
        "我先不用了",
        "那我先不用了",
        "我暂时不用了",
        "我还是不用了",
        # Politeness introduces the English words.
        "Please stop.",
        "Thanks, I changed my mind.",
        "Thank you, never mind.",
        "谢谢你，不用了",
        # The words name what they withdraw.
        "stop the refund",
        "never mind the refund",
        "don't do it",
        "don't do that",
        "do not do it",
        # "那么" leads as "那" does.
        "那么不用了",
        "那么算了",
        # Politeness glued to the word before the words.
        "好的谢谢你，不用了",
        # Politeness introduces the English words, also without a sentence end.
        "Please stop",
        "Thanks! Stop.",
        "yes, please, stop",
        # The thing the words name, with "my".
        "never mind my order",
        "stop my return",
        "don't do the refund",
    ],
)
def test_decline_words_alone_are_a_decline(turn: str) -> None:
    assert decline_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # The words of the English list behind the refusal.
        "no, forget it",
        "no, never mind",
        "no, stop",
        "no. stop",
        "no, don't bother",
        "no, leave it",
        "no, scratch that",
        "no, I changed my mind",
        "no, don't do it",
        "no, not anymore",
        "nope, never mind",
        "nah, stop",
        "No. Stop.",
        # The refusal without the comma.
        "no stop",
        "no leave it",
        # Politeness between the refusal and the words.
        "no, please stop",
        # The cancel word without the thing it names, and the Chinese word.
        "no, cancel",
        "no cancel",
        "no, 算了",
        "不是，算了",
    ],
)
def test_refusal_before_the_decline_words_leaves_a_decline(turn: str) -> None:
    assert decline_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # The refusal alone declines nothing.
        "no",
        "nope",
        "nah",
        "no, no",
        # The words say something else.
        "no, cancel failed",
        "no, I don't want to wait",
        "no, refund ORD1001",
        "no, continue",
        # Nothing is to be cancelled.
        "no, don't cancel",
        "no, 不取消",
    ],
)
def test_refusal_before_other_words_is_no_decline(turn: str) -> None:
    assert not decline_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "好的，不取消了",
        "不要取消",
        "不用取消",
        "确认，先不取消",
        "别取消",
        "取消成功了吗",
        "取消了吗",
        "不用了，帮我查一下 ORD1002 到哪了",
        "我退货了，取消",
        "不用了，我再想想",
        "不，确认",
        "不对，确认",
        "cancel order ORD1002",
        "确认",
        "yes",
        "算了，退款 ORD1001，原因是损坏",
        # A request beside the words states that request.
        "no longer need it, track order ORD1002",
        "我不用了，退款 ORD1002，原因是损坏",
        "I changed my mind, refund order ORD1002",
        "leave it; just track it",
        # "skip it" may skip the question that is asked; it is no decline.
        "skip it",
        "我真的不想说原因",
        "我不用这个",
        # Politeness beside a request is no decline.
        "please confirm",
        "thanks, track order ORD1002",
        "",
    ],
)
def test_words_that_are_not_a_decline(turn: str) -> None:
    assert not decline_only(turn)


@pytest.mark.parametrize(
    "turn", ["好的好的", "好的谢谢", "好的谢谢你", "好的多谢", "ok谢谢", "确认谢谢"]
)
def test_politeness_glued_to_the_word_is_still_an_acknowledgement(turn: str) -> None:
    # Chinese is written without spaces: the word and its politeness, or the
    # word twice, are one token.
    assert acknowledgement_only(turn)


@pytest.mark.parametrize("turn", ["不谢谢", "随便谢谢", "取消谢谢"])
def test_glued_politeness_makes_no_acknowledgement_of_other_words(turn: str) -> None:
    assert not acknowledgement_only(turn)


@pytest.mark.parametrize("turn", ["不用了谢谢", "不用了谢谢你", "不要了谢谢", "算了谢谢"])
def test_glued_politeness_is_still_a_decline(turn: str) -> None:
    assert decline_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "不需要了",
        "不要了",
        "不想要了",
        # Politeness beside the words and a particle change nothing.
        "不需要了，谢谢",
        "谢谢，不要了",
        "不需要了呢",
        "no longer need it",
        "I don't need it anymore",
        "no longer need it, thanks",
        # A subject or an intensifier before the words changes nothing.
        "我不需要了",
        "我不要了",
        "我不想要了",
        "我真的不需要了",
        "那我不要了",
        "真的不要了",
        "no longer",
        "we don't need it anymore",
        "我先不需要了",
        "那么我不要了",
        "那么我不需要了",
        # A refusal before the words changes nothing.
        "no, no longer need it",
        "nope, I don't want it anymore",
        "no, I don't need it anymore",
        # The Chinese words behind a refusal, in either language.
        "不，不要了",
        "不是，不需要了",
        "no, 不要了",
    ],
)
def test_words_that_are_a_reason_of_the_item_answer_the_reason_prompt(turn: str) -> None:
    assert answers_reason_prompt(turn)


@pytest.mark.parametrize(
    ("turn", "words"),
    [
        # The refusal that introduces the words is no part of the reason. At
        # a sentence stop it had ended the reason that followed it.
        ("no, no longer need it", "no longer need it"),
        ("nope, I don't want it anymore", "I don't want it anymore"),
        ("No. I don't want it anymore", "I don't want it anymore"),
        ("不，不要了", "不要了"),
        ("不是，不需要了", "不需要了"),
        ("no, 不要了", "不要了"),
        # Every other word stays as it was said.
        ("no longer need it", "no longer need it"),
        ("yes, no longer need it", "yes, no longer need it"),
        ("不要了，谢谢", "不要了，谢谢"),
        ("那么我不需要了", "那么我不需要了"),
    ],
)
def test_the_refusal_before_a_reason_of_the_item_is_no_part_of_it(turn: str, words: str) -> None:
    assert reason_answer_words(turn) == words


@pytest.mark.parametrize(
    "turn",
    [
        # The words alone are no reason.
        "no",
        "不",
        # The declines that name no reason of the item.
        "no, forget it",
        "不，算了",
        # A request beside the words.
        "不要了，帮我查一下 ORD1002 到哪了",
    ],
)
def test_turns_that_are_no_reason_of_the_item_have_no_reason_words(turn: str) -> None:
    assert reason_answer_words(turn) is None


@pytest.mark.parametrize(
    "turn",
    [
        # The declines that name no reason of the item withdraw the task
        # at every prompt.
        "不用了",
        "不退了",
        "不了",
        "不需要",
        "不要",
        "算了",
        "never mind",
        "forget about it",
        # A request beside the words states that request.
        "不需要了，帮我查一下 ORD1002 到哪了",
        "no longer need it, track order ORD1002",
        # Behind a subject the declines stay declines.
        "我不退了",
        "我不用了",
        "我不要退款了",
        "真的不用了",
        "真的不退了",
        "nevermind",
        "stop",
        "don't bother",
        "leave it",
        "scratch that",
        "I changed my mind",
        "yes, forget about it",
        # A sentence end changes nothing.
        "I changed my mind.",
        "yes. stop",
        "stop it",
        "never mind that",
        "stop the refund",
        "don't do it",
        "stop my return",
        "never mind my order",
        # The declines that name no reason of the item, behind a refusal.
        "no, forget it",
        "no, never mind",
        "no, stop",
        "",
    ],
)
def test_words_that_are_not_a_reason_of_the_item(turn: str) -> None:
    assert not answers_reason_prompt(turn)


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        ("track order ORD1002", True),
        ("track ORD1002", True),
        ("check order ORD1002", True),
        ("where is order ORD1002", True),
        ("查一下 ORD1002", True),
        ("查询订单 ORD1002", True),
        ("ORD1002", False),
        ("订单号 ORD1002", False),
        ("order ORD1002", False),
        ("my order is ORD1002", False),
    ],
)
def test_request_opener_states_a_request(turn: str, expected: bool) -> None:
    assert states_request(turn) is expected


@pytest.mark.parametrize(
    "turn",
    [
        "ORD1002",
        "订单号 ORD1002",
        "order ORD1002",
        "order ORD1002?",
        "my order is ORD1002",
        "it is ORD1002",
        "number ORD1002",
        "单号 ORD1002",
        "是 ORD1002",
        "ORD1002 please",
        # A pronoun beside the order states no request.
        "我的订单是 ORD1002",
        "这个订单 ORD1002",
    ],
)
def test_turn_that_only_names_an_order_is_an_order_answer(turn: str) -> None:
    assert order_answer_only(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "track order ORD1002",
        "track ORD1002",
        # Verbs that open no request span, so the opener list does not know them.
        "complain ORD1002",
        "shipping ORD1002",
        "check order ORD1002",
        "where is order ORD1002",
        "return order ORD1002",
        "cancel order ORD1002",
        "查一下 ORD1002",
        "the screen of ORD1002 arrived cracked",
    ],
)
def test_request_beside_the_order_is_no_order_answer(turn: str) -> None:
    # One word is left beside the order, so a word count alone let it pass.
    assert not order_answer_only(turn)


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        # The lookup verb stands first, then the order.
        ("查一下 ORD1002", True),
        ("查 ORD1002", True),
        ("查询 ORD1002", True),
        ("看一下 ORD1002", True),
        ("看看 ORD1002", True),
        ("看 ORD1002", True),
        ("帮我看看 ORD1002", True),
        ("帮我查一下 ORD1002", True),
        ("麻烦查一下 ORD1002", True),
        ("请查询 ORD1002", True),
        ("check ORD1002", True),
        ("query ORD1002", True),
        ("where ORD1002", True),
        ("where is ORD1002", True),
        ("look up ORD1002", True),
        ("please check ORD1002", True),
        ("can you check ORD1002", True),
        # The order stands first, then the question about it.
        ("ORD1002 在哪", True),
        ("ORD1002 在哪里", True),
        ("ORD1002 到哪了", True),
        ("ORD1002 到哪里了", True),
        ("请问 ORD1002 在哪", True),
        # An answer that reports a lookup is still the order.
        ("ORD1002", False),
        ("订单号 ORD1002", False),
        ("order ORD1002", False),
        ("my order is ORD1002", False),
        ("it is ORD1002", False),
        ("退 ORD1002", False),
        ("我要退 ORD1002", False),
        ("退掉 ORD1002", False),
        ("查到的订单号是 ORD1002", False),
        ("我查了一下，订单号是 ORD1002", False),
        ("尺寸不合适", False),
        ("check", False),
        ("查询", False),
    ],
)
def test_turn_that_opens_a_read_of_the_order(turn: str, expected: bool) -> None:
    assert opens_lookup(turn) is expected


@pytest.mark.parametrize(
    "turn",
    [
        "ORD1002",
        "订单号 ORD1002",
        "订单号：ORD1002",
        "order ORD1002",
        "my order is ORD1002",
        "the number is ORD1002",
        "12345",
    ],
)
def test_order_reference_with_no_other_word(turn: str) -> None:
    assert names_an_order_alone(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # A verb beside the order can state a request for it.
        "track ORD1002",
        "complain ORD1002",
        "return ORD1002",
        # A particle or a restatement is a word as well.
        "退 ORD1002",
        "it is ORD1002",
        "我的订单是 ORD1002",
        "就 ORD1002",
        "ORD1002 please",
        "the screen of ORD1002 arrived cracked",
    ],
)
def test_word_beside_the_order_is_no_bare_order_reference(turn: str) -> None:
    assert not names_an_order_alone(turn)


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        # A bare refusal.
        ("不", True),
        ("不是", True),
        ("不对", True),
        ("no", True),
        ("No.", True),
        ("nope", True),
        ("nah", True),
        # A bare non-answer; a particle, a stop or politeness beside it.
        ("没有", True),
        ("不知道", True),
        ("不清楚", True),
        ("不知道。", True),
        ("不知道呢", True),
        ("谢谢，不知道", True),
        ("随便", True),
        ("无所谓", True),
        ("都可以", True),
        ("没原因", True),
        ("don't know", True),
        ("don’t know", True),
        ("I don't know", True),
        ("idk", True),
        ("not sure", True),
        ("no reason", True),
        ("whatever", True),
        ("nothing", True),
        ("none", True),
        ("any", True),
        # A terse reason, also one that opens with the same word.
        ("不好吃", False),
        ("不喜欢", False),
        ("用不了", False),
        ("没有用", False),
        ("味道不对", False),
        ("没有收到货", False),
        ("不是很喜欢", False),
        ("坏了", False),
        ("too small", False),
        ("changed my mind", False),
        ("I don't want it", False),
        # "It does not work" is a reason as much as a refusal.
        ("不行", False),
        # Politeness, an acknowledgement word or the words that ask to go on
        # beside the refusal carry no answer either.
        ("no thanks", True),
        ("no, continue", True),
        ("no, please continue", True),
        ("no. go on", True),
        ("no, keep going", True),
        ("no, sure", True),
        ("no, yes", True),
        ("no, ok", True),
        # The Chinese refusal before those words, as the English one.
        ("不，好的", True),
        ("不是，好的", True),
        ("不是的，好的", True),
        ("不，继续", True),
        # The refusal opens a turn that says more.
        ("不是，是 ORD1002", False),
        ("不知道为什么坏了", False),
        ("no thanks, I will do it later", False),
        ("no, continue waiting for the part", False),
        ("no, ORD1001", False),
        ("no, cancel", False),
        # The words that ask to go on alone refuse nothing.
        ("continue", False),
    ],
)
def test_bare_refusal_or_non_answer_states_no_answer(turn: str, expected: bool) -> None:
    assert states_no_answer(turn) is expected


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        # The bare refusals: the words the rule leg knows and the ones it
        # does not, with a stop, a particle or a politeness beside them.
        ("no", True),
        ("No.", True),
        ("nope", True),
        ("nope!", True),
        ("nah", True),
        ("不", True),
        ("no thanks", True),
        ("nope, thanks", True),
        ("nah, please", True),
        ("不，谢谢", True),
        # A refusal before an acknowledgement word or one that asks to go on
        # states no more than the refusal.
        ("no, sure", True),
        ("nope, sure", True),
        ("nah, ok", True),
        ("no, continue", True),
        ("不，好的", True),
        # The refusal said twice.
        ("no, no", True),
        ("nope, nope", True),
        # A turn without an answer refuses nothing.
        ("not sure", False),
        ("don't know", False),
        ("不知道", False),
        ("随便", False),
        ("hm", False),
        ("continue", False),
        ("", False),
        # A reason of the item.
        ("no longer need it", False),
        ("no, I don't want it anymore", False),
        ("不，不要了", False),
        # A decline, a cancel or a request beside the refusal.
        ("no, forget it", False),
        ("nope, cancel", False),
        ("nope, cancel the refund", False),
        ("no, refund ORD1001", False),
        ("不是，是 ORD1002", False),
        ("no thanks, I will do it later", False),
        # Other words that refuse, which no list holds.
        ("definitely not", False),
        ("no way", False),
    ],
)
def test_a_bare_refusal_is_stated_by_the_refusal_words_alone(turn: str, expected: bool) -> None:
    assert states_refusal(turn) is expected


def test_requests_made_after_a_cancel_follow_its_reply() -> None:
    older = {"intent": "refund", "filled_slots": {"order_id": "ORD1001"}}
    queued_before = {
        "intent": "query_order",
        "query": "query order OLD",
        "queued_from": "multi_intent",
    }
    updates = queue_requests_with_cancel(
        {"message": "取消。查一下 ORD1002 到哪了", "state_stack": [older, queued_before]},
        {
            "intent": "cancel",
            "confidence": 0.93,
            "primary_query": "取消。",
            "co_detected": [
                {"intent": "track_shipping", "query": "查一下 ORD1002 到哪了", "confidence": 0.9}
            ],
        },
        "cancel",
    )
    assert updates["cancel_with_requests"] is True
    assert updates["multi_intent_stop"] is False
    # What was queued before the cancel is not brought back; an interrupted
    # task is.
    assert [frame.get("intent") for frame in updates["state_stack"]] == [
        "refund",
        "track_shipping",
    ]
    assert updates["state_stack"][-1]["queued_from"] == "multi_intent"


def test_a_request_asked_again_after_the_cancel_is_kept() -> None:
    span = "check order ORD1002"
    updates = queue_requests_with_cancel(
        {"message": f"{span}, cancel, {span}", "state_stack": []},
        {
            "intent": "cancel",
            "confidence": 0.93,
            "primary_query": "cancel",
            "co_detected": [{"intent": "query_order", "query": span, "confidence": 0.9}],
        },
        "cancel",
    )
    assert updates["cancel_with_requests"] is True
    assert [frame.get("intent") for frame in updates["state_stack"]] == ["query_order"]


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        ("取消，退款 ORD1002，原因是损坏", "取消"),
        ("取消吧，退货 ORD1002，原因是尺寸不合适", "取消吧"),
        ("算了，帮我查一下 ORD1002 到哪了", "算了"),
        ("不用了，退款 ORD1002，原因是损坏", "不用了"),
        ("不用了。退款 ORD1002，原因是损坏", "不用了"),
        ("不用了；退款 ORD1002，原因是损坏", "不用了"),
        ("那算了，退款 ORD1002，原因是损坏", "那算了"),
        ("先不办了，查一下 ORD1002 到哪了", "先不办了"),
        ("不退了，改成退货 ORD1001，原因是损坏", "不退了"),
        ("好的，不用了，退款 ORD1002，原因是损坏", "好的，不用了"),
        # A subject or an intensifier before the word changes nothing.
        ("我不用了，退款 ORD1002，原因是损坏", "我不用了"),
        # English declines outside the first list introduce a request as the
        # others do.
        ("Stop, refund order ORD1002 because damaged", "Stop"),
        ("I changed my mind, refund order ORD1002", "I changed my mind"),
        ("leave it; just track it", "leave it"),
        ("Never mind, refund order ORD1002 because damaged", "Never mind"),
        # A word of politeness introduces it as an acknowledgement does.
        ("谢谢，不用了，退款 ORD1002，原因是损坏", "谢谢，不用了"),
        ("麻烦你了，不用了，退款 ORD1002，原因是损坏", "麻烦你了，不用了"),
        ("谢谢，我不用了，退款 ORD1002，原因是损坏", "谢谢，我不用了"),
        ("谢谢，取消，退款 ORD1002，原因是损坏", "谢谢，取消"),
        ("Thanks, forget it. Refund order ORD1002 because damaged", "Thanks, forget it"),
        ("Please stop. Refund order ORD1002 because damaged", "Please stop"),
        ("谢谢你，不用了，退款 ORD1002，原因是损坏", "谢谢你，不用了"),
        ("我先不用了，退款 ORD1002，原因是损坏", "我先不用了"),
        ("好的谢谢你，不用了，退款 ORD1002，原因是损坏", "好的谢谢你，不用了"),
        ("Never mind. Track order ORD1002", "Never mind"),
        ("Forget it. Return order ORD1002 because wrong size", "Forget it"),
        # The command names what it cancels.
        ("取消订单 ORD1001，然后退货 ORD1002，原因是尺寸不合适", "取消订单 ORD1001"),
        # The cancel is asked for.
        ("可以取消吗，另外查一下 ORD1002", "可以取消吗"),
        ("我想取消这个退款，另外查一下 ORD1002", "我想取消这个退款"),
        ("can I cancel it, track order ORD1002", "can I cancel it"),
        # The whole turn.
        ("不用了", "不用了"),
    ],
)
def test_turn_opens_with_a_cancel_or_decline_clause(turn: str, expected: str) -> None:
    assert leading_control(turn) == expected


@pytest.mark.parametrize(
    "turn",
    [
        # No clause of its own.
        "不用了会怎么样",
        "谢谢，不用了会怎么样",
        # The word is not at the start of the turn: a topic stands before it.
        "退款不用了，查一下 ORD1002 到哪了",
        # The negation says the opposite.
        "不取消，退款 ORD1002，原因是损坏",
        "不要取消，退款 ORD1002，原因是损坏",
        # A question about the past is no command.
        "取消成功了吗，另外退款 ORD1002，原因是损坏",
        # The clause itself, or a later one, says that nothing is to be cancelled.
        "never mind, do not cancel it, just track order ORD1001",
        "do not cancel it, just track order ORD1001",
        "It is not the refund I want to cancel, track order ORD1001",
        "不用了，别取消退款 ORD1001",
    ],
)
def test_turn_opens_with_no_cancel_or_decline_clause(turn: str) -> None:
    assert leading_control(turn) == ""


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        ("我退货了，取消", "取消"),
        ("我已经退货了，取消退款", "取消退款"),
        ("我退货了，取消吧", "取消吧"),
        ("货我已经退回去了，取消退款", "取消退款"),
        ("之前退过货了，取消吧", "取消吧"),
        ("我昨天退货了，算了", "算了"),
        ("我已经退货了，不用退款了", "不用退款了"),
        ("I already returned it, cancel the refund", "cancel the refund"),
        ("I returned the item, cancel it", "cancel it"),
        ("I returned order ORD1001, cancel", "cancel"),
        ("I already returned it, never mind", "never mind"),
        ("The return is done, forget it", "forget it"),
        # A sentence end or a politeness word may follow the clause.
        ("我退货了，取消。", "取消"),
        ("我退货了，取消，谢谢", "取消"),
        ("I already returned it, cancel it, thanks", "cancel it"),
        # The whole turn.
        ("取消", "取消"),
        ("不用了", "不用了"),
    ],
)
def test_turn_closes_with_a_cancel_or_decline_clause(turn: str, expected: str) -> None:
    assert trailing_control(turn) == expected


@pytest.mark.parametrize(
    "turn",
    [
        "",
        # A question about the past is no command.
        "我退货了，取消了吗",
        "我退货了，取消成功了吗",
        "好的，取消成功了吗",
        # The clause asks or says something else.
        "我退货了，取消可以吗",
        "我退货了，取消订单要多久",
        "I already returned it, can I cancel",
        "I already returned it, cancel it or not",
        # The negation says the opposite.
        "我退货了，别取消",
        "我退货了，不取消",
        "I already returned it, do not cancel it",
        # A request or a statement closes the turn.
        "我退货了，查一下 ORD1001 到哪了",
        "I already returned it, track order ORD1001",
        "我已经退货了",
        "我退货了，谢谢",
    ],
)
def test_turn_closes_with_no_cancel_or_decline_clause(turn: str) -> None:
    assert trailing_control(turn) == ""


@pytest.mark.parametrize(
    ("detection", "expected"),
    [
        (
            {"intent": "return", "admission_verdict": "clarify_history", "co_detected": []},
            True,
        ),
        # A second statement of the past changes nothing.
        (
            {
                "intent": "cancel",
                "admission_verdict": "clarify_history",
                "co_detected": [{"intent": "return", "admission_verdict": "clarify_history"}],
            },
            True,
        ),
        # A request beside the statement.
        (
            {
                "intent": "track_shipping",
                "admission_verdict": "task",
                "co_detected": [{"intent": "return", "admission_verdict": "clarify_history"}],
            },
            False,
        ),
        ({"intent": "refund", "admission_verdict": "task", "co_detected": []}, False),
        ({"intent": "refund", "admission_verdict": "clarify_condition", "co_detected": []}, False),
    ],
)
def test_detection_of_the_past_only(detection: dict[str, Any], expected: bool) -> None:
    assert states_only_history(detection) == expected


def test_cancel_frame_carries_the_requests_of_the_rest_of_the_turn() -> None:
    frame = cancel_frame_with_rest(
        "不用了，",
        {
            "intent": "refund",
            "confidence": 0.9,
            "primary_query": "退款 ORD1002，原因是损坏",
            "speech_act": "action",
            "entity_index": 0,
            "admission_verdict": "task",
            "co_detected": [
                {
                    "intent": "query_order",
                    "query": "查订单 ORD1003",
                    "confidence": 0.5,
                    "speech_act": "action",
                }
            ],
        },
    )
    assert (frame["intent"], frame["primary_query"]) == ("cancel", "不用了，")
    assert frame["admission_verdict"] == "task" and frame["speech_act"] == "action"
    assert [(item["intent"], item["query"]) for item in frame["co_detected"]] == [
        ("refund", "退款 ORD1002，原因是损坏"),
        ("query_order", "查订单 ORD1003"),
    ]
    # An accepted request carries no verdict of its own.
    assert "admission_verdict" not in frame["co_detected"][0]


def test_cancel_frame_keeps_a_clarification_of_the_rest() -> None:
    frame = cancel_frame_with_rest(
        "算了，",
        {
            "intent": "refund",
            "confidence": 0.6,
            "primary_query": "如果坏了就退款 ORD1002",
            "speech_act": "conditional",
            "entity_index": 0,
            "admission_verdict": "clarify_condition",
            "co_detected": [],
        },
    )
    assert frame["intent"] == "cancel"
    assert frame["co_detected"][0]["admission_verdict"] == "clarify_condition"


@pytest.mark.parametrize(
    "rest",
    [
        # An answer to a slot is no request of its own.
        {
            "intent": "unknown",
            "confidence": 0.0,
            "primary_query": "我再想想",
            "speech_act": "action",
            "admission_verdict": "task",
            "co_detected": [],
        },
        # Nothing that can be run.
        {
            "intent": "greeting",
            "confidence": 0.9,
            "primary_query": "谢谢",
            "speech_act": "action",
            "admission_verdict": "task",
            "co_detected": [],
        },
        # A control request keeps its own reading.
        {
            "intent": "handoff",
            "confidence": 0.9,
            "primary_query": "转人工",
            "speech_act": "action",
            "admission_verdict": "task",
            "co_detected": [],
        },
        {
            "intent": "unknown",
            "confidence": 0.0,
            "primary_query": "",
            "speech_act": "action",
            "admission_verdict": "task",
            "co_detected": [{"intent": "cancel", "query": "取消", "confidence": 0.9}],
        },
        # A question about the past adds nothing to do.
        {
            "intent": "cancel",
            "confidence": 0.5,
            "primary_query": "取消成功了吗",
            "speech_act": "historical",
            "admission_verdict": "clarify_history",
            "co_detected": [],
        },
    ],
)
def test_cancel_frame_needs_a_request_after_the_clause(rest: dict[str, object]) -> None:
    assert cancel_frame_with_rest("不用了，", rest) == {}


@pytest.mark.parametrize(
    ("message", "span", "pieces"),
    [
        # Nothing is asked for.
        ("取消", "取消", []),
        # A request before the cancel is retracted by it.
        (
            "查一下 ORD1002 到哪了，然后取消",
            "取消",
            [{"intent": "track_shipping", "query": "查一下 ORD1002 到哪了"}],
        ),
        # A second cancel retracts what was asked for between the two.
        (
            "取消。查一下 ORD1002 到哪了。再取消",
            "取消。",
            [
                {"intent": "track_shipping", "query": "查一下 ORD1002 到哪了。"},
                {"intent": "cancel", "query": "再取消"},
            ],
        ),
        # The spans are not found in the turn, so their order is unknown.
        (
            "compound",
            "cancel",
            [{"intent": "refund", "query": "refund order ORD1002 because damaged"}],
        ),
        # No text to run.
        ("取消。", "取消。", [{"intent": "refund", "query": ""}]),
        # Nothing that can be queued.
        ("取消。", "取消。", [{"intent": "handoff", "query": "转人工"}]),
    ],
)
def test_cancel_without_a_request_after_it_keeps_its_stop(
    message: str, span: str, pieces: list[dict[str, Any]]
) -> None:
    detection = {"intent": "cancel", "confidence": 0.93, "primary_query": span}
    updates = queue_requests_with_cancel(
        {"message": message, "state_stack": []}, {**detection, "co_detected": pieces}, "cancel"
    )
    # No queue, no flag and no overflow notice.
    assert updates == {}


def test_turn_start_forgets_a_cancel_that_kept_requests() -> None:
    assert begin_turn({"cancel_with_requests": True})["cancel_with_requests"] is False


@pytest.mark.parametrize(
    "text",
    [
        "别取消",
        "不要取消",
        "不取消",
        "不用取消",
        "我不打算取消",
        "我没说要取消",
        "没有说要取消",
        "没有要取消",
        "没想取消",
        "没取消",
        "不是要取消",
        "不是说要取消退款",
        "不是想取消",
        "取消不了",
        "不能取消",
        "无法取消",
        "don't cancel",
        "do not cancel it",
        "Do not cancel the refund",
        "It is not the refund I want to cancel",
        "I do not want to cancel it",
        "not cancel",
        "never cancel it",
        "no need to cancel",
        "without cancelling",
        # The "不" that negates follows the question form.
        "能不能不取消",
        "可不可以不取消",
        "是不是不取消",
    ],
)
def test_the_text_says_nothing_is_to_be_cancelled(text: str) -> None:
    assert denies_cancel(text)


@pytest.mark.parametrize(
    "text",
    [
        "取消",
        "取消订单 ORD1001",
        "取消退款",
        "算了",
        "不用了",
        "cancel it",
        # The negation follows the cancel word.
        "cancel the order, not the refund",
        "cancel it, not the return",
        "I want to cancel, not return",
        "不是退款，取消订单 ORD1001",
        "Don't refund, cancel it",
        "Do not refund, cancel it",
        "取消退款，不是退货",
        # The negation belongs to the clause before.
        "I did not order this, cancel it",
        "not sure, cancel it",
        "yes, cancel it",
        # A question of ability: the "不" stands inside the question form.
        "能不能取消",
        "可不可以取消",
        "需不需要取消",
        "是不是要取消",
        "能不能帮我取消",
    ],
)
def test_the_text_asks_for_the_cancel(text: str) -> None:
    assert not denies_cancel(text)


@pytest.mark.parametrize(
    "turn",
    [
        # Asked for in English.
        "can I cancel the refund?",
        "would you cancel the refund",
        "Will you cancel the refund for me?",
        "can you cancel the refund for me?",
        "okay, can I cancel the refund?",
        "I want to cancel the refund",
        "cancel the refund for order ORD1001",
        # Asked for in Chinese.
        "我可以取消这个退款吗",
        "可以取消退款吗",
        "取消退款可以吗",
        "可以帮我取消退款吗",
        "麻烦取消退款",
        "退款能取消吗",
        "这个退款可以取消吗",
        "请问可以取消退款吗",
        "我想取消这个退款",
        "我想取消退款，可以吗",
        "是否可以取消退款",
        "能不能取消",
        "帮我取消 ORD1001 的退款",
        "退款 ORD1002 可以取消吗",
        "我不想退款了，可以取消吗",
        "退款可以取消吗",
        "订单可以取消吗",
        "我的订单可以取消吗",
        "取消退款一下",
        "帮我取消一下退款",
        "我需要取消退款",
        "我想取消这个退款，可以吗",
        "那我能取消这个退款吗",
        "我还是取消退款吧",
        "需不需要取消",
        # What is cancelled comes first, after a lead.
        "那退款可以取消吗",
        "请问退款可以取消吗",
        "请问退款 ORD1002 可以取消吗",
        # The return is named "换货".
        "换货可以取消吗",
        "退换货可以取消吗",
        "取消换货",
        # Asked for with "还", "现在" or "方便".
        "还能取消退款吗",
        "还可以取消吗",
        "现在还能取消退款吗",
        "退款还能取消吗",
        "退款现在还能取消吗",
        "ORD1001 的退款还能取消吗",
        "还可以取消这个退款吗",
        "换货还能取消吗",
        "还能取消退货吗",
        "方便取消退款吗",
        "取消退款方便吗",
        "退款方便取消吗",
        # Asked for in English, with "still" and "now".
        "can I still cancel the refund?",
        "can I now cancel the refund?",
        "could you cancel the refund now?",
        "is it ok to cancel the refund?",
        "would it be alright to cancel the refund?",
        # The passive form asks the same.
        "can the refund be cancelled?",
        "could the refund be cancelled",
        "can my refund still be cancelled?",
        "could it be cancelled?",
        # A lead clause.
        "好的，可以取消吗",
        "yes, can I cancel the refund?",
    ],
)
def test_the_turn_asks_for_the_cancel(turn: str) -> None:
    assert asks_to_cancel(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # How to cancel, and whether it can be done at all.
        "怎么取消退款",
        "退款要怎么取消",
        "请问退款怎么取消",
        "请问怎么取消退款",
        "how do I cancel the refund",
        "is it possible to cancel the refund",
        "取消退款多久到账",
        "取消退款要多久",
        "取消可以退多少钱",
        # A question about the cancel itself.
        "取消退款要收费吗",
        "请问取消退款要收费吗",
        "取消退款流程是什么",
        "取消退款有手续费吗",
        # A reason that names a cancel.
        "取消订单失败可以退款吗",
        # A question about the past.
        "取消成功了吗",
        "我取消退款了",
        "取消退款了吗",
        # The negation says the opposite.
        "不取消",
        "别取消",
        "取消不了",
        "能不能不取消",
        "don't cancel it",
        # Something else beside the ask.
        "可以取消吗，另外查一下 ORD1002",
        "can I cancel the refund and refund order ORD1002 instead?",
        "never mind, cancel the refund",
        # A question about the cancel, not the ask.
        "取消退款还要钱吗",
        "can I cancel the refund later?",
        "would the refund be cancelled automatically",
        # Other turns.
        "ORD1001",
        "确认",
        "不用了",
    ],
)
def test_the_turn_does_not_ask_for_the_cancel(turn: str) -> None:
    assert not asks_to_cancel(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # The fee, the process and the difficulty of the cancel.
        "取消退款收费吗",
        "取消退款有费用吗",
        "取消退款有手续费吗",
        "取消退款需要手续费吗",
        "取消退款免费吗",
        "取消退款是免费的吗",
        "取消退款要钱吗",
        "取消退款收费不",
        "取消退款要不要钱",
        "取消退款会扣钱吗",
        "取消退款有其他费用吗",
        "取消退款要付钱吗",
        "取消退款步骤是什么",
        "取消退款有哪些步骤",
        "取消退款流程是怎样的",
        "取消退款需要什么手续",
        "取消退款需要什么材料",
        "取消退款流程",
        "取消退款麻烦吗",
        "取消退款难吗",
        "取消退款困难吗",
        "取消退款复杂吗",
        "取消退款容易吗",
        "取消退款麻不麻烦",
        "取消退款难不难",
        "取消退款是不是很麻烦",
        "取消退款好办吗",
        # What the cancel does to the customer, and what comes after it.
        "取消退款有影响吗",
        "取消退款有什么影响",
        "取消退款会影响信用吗",
        "取消退款有什么后果",
        "取消退款有什么坏处",
        "取消退款有风险吗",
        "取消退款会不会有影响",
        "取消退款会不会影响信用",
        "取消退款之后还能再退吗",
        "取消退款后还能退款吗",
        "取消退款以后还能退吗",
        "取消退款后可以再申请吗",
        "取消退款能退多少钱",
        "取消退款能退全款吗",
        "取消退款是全额退款吗",
        "取消退款能退多少",
        "取消退款会扣多少",
        "取消退款在哪里取消",
        "取消退款能在网上取消吗",
        "取消退款需要本人去吗",
        # With a lead, or with the order named.
        "取消 ORD1001 的退款要收费吗",
        "取消我的退款要收费吗",
        "那取消退款要收费吗",
        "我取消退款要收费吗",
        "取消退款的流程是什么",
        "取消退款的话要收费吗",
        "取消退款会收费吗",
        "取消退款需要收费吗",
        "取消退款要收费吗？谢谢",
        "请问取消退款要收费吗",
        # What is cancelled comes first.
        "退款取消要收费吗",
        "退款取消了要收费吗",
        "退款取消后还能再申请吗",
        "取消了退款还能再申请吗",
        # The cancel word names what waits, or the order.
        "取消订单有手续费吗",
        "取消订单流程是什么",
        "取消它要收费吗",
        "取消这个要收费吗",
        "取消可以退多少钱",
        "取消订单要收费吗",
        # The action itself.
        "退款要收费吗",
        "退款有手续费吗",
        "退款能退多少钱",
        "退款流程是什么",
        "退款有运费吗",
        "退货要运费吗",
        "退款会影响信用吗",
        "退款后还能再买吗",
        "退款能退全款吗",
        "退款是原路返回吗",
        "退货要收费吗",
        "退货有运费吗",
        "退货流程是什么",
        "退货需要自己寄回吗",
        # Asked in English.
        "is there a cancellation fee?",
        "are there any fees for cancelling the refund?",
        "does cancelling the refund cost anything?",
        "is it free to cancel the refund?",
        "what is the process to cancel the refund?",
        "are there any fees to cancel the refund?",
        "is there a penalty for cancelling the refund?",
        "how much do I get back if I cancel the refund?",
        "will cancelling the refund affect my credit?",
        "can I cancel the refund and apply again later?",
        "is it possible to cancel the refund for free?",
        "where can I cancel the refund?",
        "does the refund cost anything?",
        "is there a fee for the refund?",
        "how long does a refund take?",
        "do I need to pay for the return?",
        "is there a fee to cancel the refund?",
        "does it cost anything to cancel the refund",
        "is cancelling the refund free?",
        "what is the cancellation fee?",
        "will I be charged for cancelling the refund?",
        "is it hard to cancel the refund?",
        "what happens if I cancel the refund?",
        "can I cancel the refund later?",
        "is there a cancellation fee",
        "What is the refund policy?",
        # A word of politeness opens the turn and carries nothing.
        "please, is there a cancellation fee?",
        "thanks, is there a cancellation fee?",
        "thank you, is there a cancellation fee?",
        "取消退款要收费吗，谢谢",
        # A filler opens the turn and carries nothing.
        "well, is there a cancellation fee?",
        "so is there a cancellation fee?",
        "then, is there a cancellation fee?",
        "and is there a cancellation fee?",
        "那么，退款要收费吗",
        "那个，取消退款要收费吗",
        # A word of asking, an apology or a filler only introduces the question.
        "请问，退款流程是什么",
        "请问，取消订单要收费吗",
        "请问一下，退款要手续费吗",
        "问一下，退款要手续费吗",
        "想问一下，退款流程是什么",
        "我想问一下，退款流程是什么",
        "麻烦问一下，退款要手续费吗",
        "不好意思，退款流程是什么",
        "打扰一下，退款要手续费吗",
        "对了，退款要手续费吗",
        "excuse me, is there a cancellation fee?",
        "may I ask, does the refund cost anything?",
        "can I ask, is there a cancellation fee?",
        "I'd like to ask, is there a cancellation fee?",
        "I was wondering, does the refund cost anything?",
        "quick question: does the refund cost anything?",
    ],
)
def test_the_turn_asks_about_the_policy_of_the_task(turn: str) -> None:
    assert asks_task_policy(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # A cancel that is asked for withdraws what is waiting.
        "can I cancel the refund?",
        "我可以取消这个退款吗",
        "麻烦取消退款",
        "取消退款吗",
        "取消退款可以吗",
        "订单可以取消吗",
        "can the refund be cancelled?",
        "can I still cancel the refund?",
        "is it ok to cancel the refund?",
        "would it be alright to cancel the refund?",
        # Commands.
        "取消退款",
        "取消",
        "取消订单",
        "取消退款申请",
        "取消 ORD1001 的退款",
        "cancel the refund",
        "please cancel the refund",
        "I want to cancel the refund",
        # Something else beside the question.
        "取消退款，另外查一下 ORD1002",
        "取消退款要收费吗，另外查一下 ORD1002",
        "取消退款，可以吗",
        "退款要收费吗？那就退款 ORD1001 吧",
        "取消退款可以吗，费用怎么算",
        "退货要收费吗，那退款 ORD1001",
        "退款要收费吗，退款 ORD1001",
        "退款 ORD1001，要收费吗",
        # Requests.
        "退款 ORD1001",
        "退款",
        "退款 ORD1001，原因是损坏",
        "退款 ORD1001，原因是运费太贵",
        "can you process the refund?",
        "can I return the order and pay the difference for an exchange?",
        "can I get a free return?",
        "can I return it again?",
        "I want a refund",
        # A request that names an order beside a question about it.
        "退款 ORD1001 要收费吗",
        "退货 ORD1001 运费多少",
        "退款 ORD1001 收费吗",
        # Statements.
        "退款多少钱",
        "退款给我",
        "退货收费",
        "退款收据",
        "退款取消",
        "退货取消",
        # Reasons, history and refusals.
        "取消订单失败可以退款吗",
        "取消退款了吗",
        "退款取消了吗",
        "我取消退款了",
        "不取消退款",
        "别取消",
        "取消不了",
        "取消退款不",
        "what happened to my refund",
        "what is my refund status",
        "is there a problem with my refund?",
        "is my refund done",
        "where is my refund",
        "退款有问题",
        "退款给我吗",
        "退款收费",
        "退款费用",
        # An acknowledgement opens the turn: not the question's alone. Beside a
        # waiting task the word keeps its own effect.
        "yes; what is your return policy?",
        "yes; is there a cancellation fee?",
        "yes, is there a cancellation fee?",
        "okay, is there a cancellation fee?",
        "okay is there a cancellation fee?",
        "yeah, does the refund cost anything?",
        "好的，取消退款要收费吗",
        "确认，取消退款要收费吗",
        "是的，取消退款要收费吗",
        "是的，取消退款要收费吗？谢谢",
        "嗯，退款流程是什么",
        # A filler or a word of politeness opens a request.
        "well, refund ORD1001",
        "so 取消退款 ORD1001",
        # A word of asking opens a request, or the question stands beside one.
        "请问，退款 ORD1001，原因是损坏",
        "不好意思，我想退货 ORD1001，原因是尺寸不合适",
        "excuse me, refund order ORD1001 because damaged",
        "请问，退款流程是什么，退款 ORD1001",
        # Slot answers and other turns.
        "ORD1001",
        "损坏",
        "是的",
        "确认",
        "不用了",
    ],
)
def test_the_turn_does_not_ask_about_the_policy(turn: str) -> None:
    assert not asks_task_policy(turn)


@pytest.mark.parametrize(
    "turn",
    [
        "yes; is there a cancellation fee?",
        "yes, is there a cancellation fee?",
        "yes. is there a cancellation fee?",
        "okay, is there a cancellation fee?",
        "okay is there a cancellation fee?",
        "yeah, does the refund cost anything?",
        "yes; what is your return policy?",
        "好的，取消退款要收费吗",
        "确认，取消退款要收费吗",
        "是的，取消退款要收费吗",
        "是的，取消退款要收费吗？谢谢",
        "嗯，退款流程是什么",
        "好的，请问取消退款要收费吗",
        # The word of asking stands between the word and the question.
        "好的，请问，取消退款要收费吗",
        "嗯，请问，退款流程是什么",
    ],
)
def test_the_turn_opens_with_an_acknowledgement_and_asks_about_the_policy(turn: str) -> None:
    assert acknowledged_task_policy(turn)
    assert not asks_task_policy(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # The question alone, behind politeness or a filler.
        "取消退款要收费吗",
        "is there a cancellation fee?",
        "please, is there a cancellation fee?",
        "well, is there a cancellation fee?",
        "那么，退款要收费吗",
        # The word alone, or beside something else.
        "yes",
        "确认",
        "好的，取消退款",
        "确认，退款 ORD1001",
        "yes; can I cancel the refund?",
        "yes; how do I cancel the refund?",
        "okay, track order ORD2002",
        # The question beside a request.
        "好的，取消退款要收费吗，退款 ORD1001",
        "yes; is there a cancellation fee? refund ORD1002",
    ],
)
def test_the_turn_does_not_open_with_an_acknowledgement_and_ask_about_the_policy(
    turn: str,
) -> None:
    assert not acknowledged_task_policy(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # The Chinese words, and the English ones.
        "好的，取消退款要收费吗",
        "可以的，取消退款要收费吗",
        "是的，退款流程是什么",
        "嗯，退款要手续费吗",
        "确认，取消退款要收费吗",
        "yes; is there a cancellation fee?",
        "okay, is there a cancellation fee?",
        "yeah, does the refund cost anything?",
        # Politeness before the word; the word beside a request.
        "thanks, yes; is there a cancellation fee?",
        "好的谢谢，取消退款要收费吗",
        "好的，取消吧",
        "yes, refund ORD1002",
    ],
)
def test_the_turn_opens_with_an_acknowledgement_word(turn: str) -> None:
    assert opens_with_acknowledgement(turn)


@pytest.mark.parametrize(
    "turn",
    [
        # Politeness or a filler alone opens nothing.
        "please, is there a cancellation fee?",
        "go ahead, is there a cancellation fee?",
        "well, is there a cancellation fee?",
        # A question, a refusal, a request, or nothing.
        "取消退款要收费吗",
        "请问，取消退款要收费吗",
        "no, is there a cancellation fee?",
        "不，好的",
        "refund ORD1001",
        "",
    ],
)
def test_the_turn_does_not_open_with_an_acknowledgement_word(turn: str) -> None:
    assert not opens_with_acknowledgement(turn)


@pytest.mark.parametrize(
    ("text", "rest"),
    [
        # The clause is taken off; what follows is read on its own.
        (
            "It is not the refund I want to cancel, track order ORD1001",
            "track order ORD1001",
        ),
        ("别取消，查一下 ORD1001 到哪了", "查一下 ORD1001 到哪了"),
        ("我没说要取消，原因是损坏", "原因是损坏"),
        # Only the clause that denies: the one before stays.
        (
            "never mind, do not cancel it, just track order ORD1001",
            "never mind, just track order ORD1001",
        ),
        # Nothing else on the turn.
        ("我没说要取消", ""),
        ("don't cancel", ""),
        # No such clause: the turn is given back as typed.
        ("取消，退款 ORD1002", "取消，退款 ORD1002"),
        ("cancel the order, not the refund", "cancel the order, not the refund"),
    ],
)
def test_the_denied_cancel_clause_is_taken_off_the_turn(text: str, rest: str) -> None:
    assert strip_denied_cancel(text) == rest


@pytest.mark.parametrize(
    ("turn", "question"),
    [
        # A word of asking opens the turn.
        ("请问，退款流程是什么", "退款流程是什么"),
        ("请问一下，退款要手续费吗", "退款要手续费吗"),
        ("请问 退款流程是什么", "退款流程是什么"),
        ("麻烦请问一下，退款要手续费吗", "退款要手续费吗"),
        ("请教一下，退款流程是什么", "退款流程是什么"),
        ("顺便问一下，退款流程是什么", "退款流程是什么"),
        ("打扰了，退款流程是什么", "退款流程是什么"),
        ("excuse me, is there a cancellation fee?", "is there a cancellation fee?"),
        ("may I ask, does the refund cost anything?", "does the refund cost anything?"),
        ("quick question: does the refund cost anything?", "does the refund cost anything?"),
        # An acknowledgement opens it.
        ("好的，请问，取消退款要收费吗", "取消退款要收费吗"),
        ("okay is there a cancellation fee?", "is there a cancellation fee?"),
        # Politeness or a filler opens it.
        ("please, is there a cancellation fee?", "is there a cancellation fee?"),
        ("well, is there a cancellation fee?", "is there a cancellation fee?"),
        ("那么，退款要收费吗", "退款要收费吗"),
        # The end of the question stays, and so does a second question.
        ("请问，退款流程是什么？", "退款流程是什么？"),
        ("请问，退款流程是什么，取消退款要收费吗", "退款流程是什么，取消退款要收费吗"),
        ("请问，退款流程是什么？取消退款要收费吗", "退款流程是什么？取消退款要收费吗"),
        (
            "excuse me, is there a cancellation fee? does the refund cost anything?",
            "is there a cancellation fee? does the refund cost anything?",
        ),
        # A word of politeness after the question closes nothing.
        ("请问，退款流程是什么，谢谢", "退款流程是什么"),
        ("取消退款要收费吗？谢谢", "取消退款要收费吗？"),
        ("thanks, yes; is there a cancellation fee?", "is there a cancellation fee?"),
    ],
)
def test_the_question_is_asked_for_without_the_words_that_open_the_turn(
    turn: str, question: str
) -> None:
    assert policy_question_text(turn) == question


@pytest.mark.parametrize(
    "turn",
    [
        # No word opens the question.
        "退款流程是什么",
        "is there a cancellation fee?",
        # The word is glued to the question without a comma: asked for as typed.
        "请问取消退款要收费吗",
        # No question about the policy of the task.
        "退款 ORD1001",
        "refund order ORD1001 because damaged",
        "请问，怎么退款",
        "你好，退款流程是什么",
        "请问，取消退款可以吗",
        "yes",
        "",
    ],
)
def test_a_turn_that_is_no_policy_question_is_asked_for_as_typed(turn: str) -> None:
    assert policy_question_text(turn) == turn


@pytest.mark.parametrize("word", WAYS_OF_ASKING)
def test_a_way_of_asking_alone_answers_nothing(word: str) -> None:
    # Beside an open prompt the bare word was taken as the answer of the
    # prompt: the refund was staged with the word as its reason, and the word
    # typed after it ran it. With the question mark, behind an acknowledgement
    # or a filler, with thanks after it, the word states as little.
    for turn in (word, f"{word}？", f"好的，{word}", f"嗯，{word}", f"{word}，谢谢"):
        assert acknowledgement_words_only(turn), turn


@pytest.mark.parametrize(
    "turn",
    [
        # A question is never one, the word glued to its question included.
        "请问退款要多久",
        "请问可以退款吗？",
        # Nor a word with an answer or an order after it.
        "请问，尺寸不合适",
        "问一下 ORD1002",
    ],
)
def test_a_way_of_asking_with_more_words_is_an_answer(turn: str) -> None:
    assert not acknowledgement_words_only(turn)
