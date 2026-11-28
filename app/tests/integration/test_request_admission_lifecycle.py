"""Compiled lifecycle regressions for request admission and safe continuations."""

import time
from typing import Any

import pytest

from app.models.enums.intent import Intent
from app.services.intent.base import CoDetectedIntent, IntentDetection, IntentResult
from app.services.intent.multi_intent import WAYS_OF_ASKING
from app.services.intent.rule_based import RuleBasedIntentDetector
from app.tests.integration.test_multi_intent_queue import Detector, invoke, setup_graph


class AdmissionDetector(Detector):
    """Deterministic speech-act fixtures isolate admission from lexical parsing."""

    def __init__(self, primary: tuple[str, str, str], *secondary: tuple[str, str, str]) -> None:
        self.frames = (primary, *secondary)

    async def detect_multi(
        self, query: str, context: dict[str, Any] | None = None
    ) -> IntentDetection:
        if query != "compound":
            return await super().detect_multi(query, context)
        intent, span, act = self.frames[0]
        return IntentDetection(
            primary=IntentResult(Intent(intent), 0.95),
            primary_query=span,
            speech_act=act,
            co_detected=[
                CoDetectedIntent(Intent(i), 0.9, query=q, speech_act=a)
                for i, q, a in self.frames[1:]
            ],
        )


async def test_clarification_never_enters_agent_or_changes_existing_task() -> None:
    from unittest.mock import AsyncMock, Mock

    agent = Mock()
    agent.run = AsyncMock(side_effect=AssertionError("Non-request reached agent"))
    graph, calls, _, _ = setup_graph(
        intent_detector=AdmissionDetector(("refund", "Already refunded ORD1002", "historical")),
        agent_service=agent,
    )
    prior = {"order_id": "ORD1001"}
    await graph.aupdate_state(
        {"configurable": {"thread_id": "queue"}},
        {"intent": "refund", "filled_slots": prior, "pending_slots": ["reason"]},
    )
    result = await invoke(graph)
    assert result["filled_slots"] == prior
    assert result["pending_slots"] == ["reason"]
    assert not result.get("pending_confirmation") and not calls
    agent.run.assert_not_awaited()


async def test_conditional_acknowledgment_executes_only_read() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    assert not result.get("pending_confirmation") and not calls
    read = await invoke(graph, "yes")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not read.get("pending_confirmation")
    await invoke(graph, "yes")
    assert len(calls) == 1


@pytest.mark.parametrize("ack", ["yes", "确认", "好的"])
async def test_history_acknowledgment_executes_only_read(ack: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    asked = await invoke(graph, "我上周退货了 ORD1001")
    assert asked.get("admission_clarify") and not calls
    # The word answers "check its status". Taken as a confirmation with
    # nothing to confirm, it promised processing and did nothing.
    read = await invoke(graph, ack)
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not read.get("pending_confirmation")
    await invoke(graph, ack)
    assert len(calls) == 1


async def test_history_acknowledgment_without_order_asks_for_it() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款到账了吗")
    read = await invoke(graph, "yes")
    assert read["pending_slots"] == ["order_id"] and not calls
    final = await invoke(graph, "ORD1001")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not final.get("pending_confirmation")


@pytest.mark.parametrize(
    ("staging", "question", "ack"),
    [
        ("退款 ORD1001，原因是损坏", "退款到账了吗 ORD1002", "确认"),
        (
            "Refund order ORD1001 because damaged",
            "Has my refund for order ORD1002 been processed?",
            "confirm",
        ),
    ],
)
async def test_history_acknowledgment_never_runs_the_waiting_write(
    staging: str, question: str, ack: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, staging)
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    asked = await invoke(graph, question)
    assert asked.get("admission_clarify")
    assert asked["pending_confirmation"] == staged["pending_confirmation"]
    # The word answers "check its status, or start a new one?". Run as the
    # command, it executed the refund that waited for its own "确认".
    read = await invoke(graph, ack)
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1002")]
    assert not read.get("pending_confirmation")
    # The write waits as an interrupted task; a new request stages it again.
    again = await invoke(graph, staging)
    assert again["pending_confirmation"]["args"] == staged["pending_confirmation"]["args"]
    assert not any(i == "refund" for i, _ in calls)


@pytest.mark.parametrize("question", ["退款到账了吗", "如果不需要退款就取消"])
async def test_expired_proposal_asks_again_and_still_cannot_run_a_staged_write(
    question: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    await invoke(graph, question)
    later = time.time() + 301
    monkeypatch.setattr(time, "time", lambda: later)
    reasked = await invoke(graph, "yes")
    assert reasked.get("admission_clarify") and not calls
    # The question asked again keeps its own evidence, so the renewed "yes"
    # still reaches the status read and not the refund waiting behind it.
    asked_order = await invoke(graph, "yes")
    assert asked_order["pending_slots"] == ["order_id"]
    assert not asked_order.get("pending_confirmation")
    await invoke(graph, "ORD1002")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1002")]


async def test_clarification_does_not_poison_next_explicit_request() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "I already returned order ORD1001 because damaged")
    result = await invoke(graph, "Please refund order ORD1002 because defective")
    assert not result.get("admission_clarify")
    assert result["pending_confirmation"]["args"]["order_id"] == "ORD1002"
    await invoke(graph, "yes")
    assert [a["order_id"] for _, a in calls] == ["ORD1002"]


async def test_historical_read_does_not_run_new_query() -> None:
    detector = AdmissionDetector(("query_order", "I already checked order ORD1001", "historical"))
    graph, calls, _, _ = setup_graph(intent_detector=detector)
    result = await invoke(graph)
    assert not calls and not result.get("pending_confirmation")
    assert result.get("admission_clarify")


async def test_informational_write_label_routes_to_knowledge() -> None:
    detector = AdmissionDetector(("refund", "What does refund mean?", "informational"))
    graph, calls, faq, _ = setup_graph(intent_detector=detector)
    result = await invoke(graph)
    assert not calls and not result.get("pending_confirmation")
    faq.match.assert_awaited_once_with("What does refund mean?")
    assert result["intent"] == "faq"


async def test_secondary_history_cannot_complete_existing_write_slots() -> None:
    detector = AdmissionDetector(
        ("policy", "What is your policy?", "informational"),
        ("refund", "I already refunded ORD1001 because damaged", "historical"),
    )
    graph, calls, _, _ = setup_graph(intent_detector=detector)
    await graph.aupdate_state(
        {"configurable": {"thread_id": "queue"}},
        {"intent": "refund", "filled_slots": {"order_id": "ORD1001"}, "pending_slots": ["reason"]},
    )
    result = await invoke(graph)
    assert not calls and not result.get("pending_confirmation")
    assert "FAQ answer:" in result["response"]


@pytest.mark.parametrize("act", ["historical", "conditional", "informational", "alternative"])
async def test_nonaction_cancel_secondary_cannot_veto_current_read(act: str) -> None:
    detector = AdmissionDetector(
        ("query_order", "query order ORD1001", "action"),
        ("cancel", "cancel order ORD1002", act),
    )
    graph, calls, _, _ = setup_graph(intent_detector=detector)
    await invoke(graph)
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]


async def test_informational_primary_cannot_supply_active_write_reason() -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await graph.aupdate_state(
        {"configurable": {"thread_id": "queue"}},
        {"intent": "refund", "filled_slots": {"order_id": "ORD1001"}, "pending_slots": ["reason"]},
    )
    result = await invoke(graph, "How do I refund order ORD1001 because damaged?")
    assert not calls and not result.get("pending_confirmation")
    faq.match.assert_awaited_once()


async def test_conditional_read_cannot_supply_active_write_reason() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await graph.aupdate_state(
        {"configurable": {"thread_id": "queue"}},
        {"intent": "refund", "filled_slots": {"order_id": "ORD1001"}, "pending_slots": ["reason"]},
    )
    await invoke(graph, "If damaged, refund order ORD1001 because defective")
    result = await invoke(graph, "yes")
    assert not result.get("pending_confirmation")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]


@pytest.mark.parametrize("override", ["cancel", "handoff", "deny"])
async def test_conditional_ack_respects_same_turn_override(override: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If damaged, refund order ORD1001 because defective")
    message = {
        "handoff": "yes; transfer me to a human",
        "deny": "yes; no",
        "cancel": "yes; cancel",
    }[override]
    result = await invoke(graph, message)
    assert not calls
    assert result["intent"] == override
    assert not result.get("pending_admission_request")


async def test_authorized_conditional_read_bypasses_unrestricted_agent() -> None:
    from unittest.mock import AsyncMock, Mock

    from app.services.agent.service import AgentService
    from app.services.dialogue.tools import ToolDefinition, ToolRegistry
    from app.services.llm.base import LLMResponse

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="refund",
            intent="refund",
            description="refund",
            required_slots=["order_id"],
            handler=lambda args: {"status": "done"},
            requires_confirmation=True,
        )
    )
    llm = Mock()
    llm.generate_with_tools = AsyncMock(
        return_value=LLMResponse(
            content="",
            model="offline",
            tool_calls=[
                {
                    "id": "wrong-write",
                    "name": "refund",
                    "arguments": '{"order_id":"ORD1001","reason":"defective"}',
                }
            ],
        )
    )
    graph, calls, _, _ = setup_graph(
        intent_detector=RuleBasedIntentDetector(),
        agent_service=AgentService(llm, registry),
    )
    await invoke(graph, "If damaged, refund order ORD1001 because defective")
    result = await invoke(graph, "yes")
    assert not result.get("pending_confirmation")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    llm.generate_with_tools.assert_not_awaited()


def _query_policy() -> dict[str, Any]:
    return {
        "version": 1,
        "request_id": "read-request",
        "mode": "read_only",
        "user_id": 1,
        "intents": ["query_order"],
        "target_order_id": "ORD1001",
    }


def _forbidden_agent() -> Any:
    from unittest.mock import AsyncMock, Mock

    agent = Mock()
    agent.run = AsyncMock(side_effect=AssertionError("Query grant reached unrestricted agent"))
    return agent


@pytest.mark.parametrize("interruption", ["what is your return policy?", "transfer me to a human"])
async def test_read_policy_survives_interruption_and_resume(interruption: str) -> None:
    agent = _forbidden_agent()
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector(), agent_service=agent)
    await invoke(graph, "If damaged, refund because defective")
    ack = await invoke(graph, "yes")
    assert ack["pending_slots"] == ["order_id"]
    assert not ack.get("pending_admission_request")
    original = ack["request_policy"]
    interrupted = await invoke(graph, interruption)
    suspended = interrupted["state_stack"][-1]
    assert suspended["request_policy"] == original
    assert suspended["request_policy_required"] is True
    resumed = await invoke(graph, "yes")
    assert resumed["request_policy"]["request_id"] == original["request_id"]
    assert resumed["request_policy"]["mode"] == "read_only"
    assert not resumed.get("pending_confirmation")
    final = await invoke(graph, "ORD1001")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not final.get("request_policy") and not final.get("request_policy_required")
    assert not final.get("pending_admission_request")
    agent.run.assert_not_awaited()


@pytest.mark.parametrize("secondary", ["what is your return policy?", "track order ORD2002"])
async def test_finished_read_clears_policy_before_queued_successor(secondary: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If damaged, refund order ORD1001 because defective")
    final = await invoke(graph, "yes; " + secondary)
    assert calls[0][0] == "query_order"
    if secondary.startswith("track"):
        assert calls[1][0] == "track_shipping" and calls[1][1]["order_id"] == "ORD2002"
    assert not final.get("pending_admission_request")
    assert not final.get("request_policy") and not final.get("request_policy_required")


async def test_read_checkpoint_roundtrip_preserves_policy_and_binds_answer(tmp_path: Any) -> None:
    import json

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    agent = _forbidden_agent()
    graph, _, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector(), agent_service=agent)
    await invoke(graph, "If damaged, refund because defective")
    ack = await invoke(graph, "yes")
    await invoke(graph, "what is your return policy?")
    snapshot = await graph.aget_state({"configurable": {"thread_id": "queue"}})
    serializer = JsonPlusSerializer()
    kind, payload = serializer.dumps_typed(snapshot.values)
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(payload)
    restored = serializer.loads_typed((kind, checkpoint.read_bytes()))
    assert restored["state_stack"][-1]["request_policy"] == ack["request_policy"]
    # A separate compiled graph consumes the serialized producer's state.
    second, calls, _, _ = setup_graph(
        intent_detector=RuleBasedIntentDetector(), agent_service=agent
    )
    await second.aupdate_state({"configurable": {"thread_id": "queue"}}, restored)
    resumed = await invoke(second, "yes")
    assert json.dumps(resumed["request_policy"], sort_keys=True) == json.dumps(
        ack["request_policy"], sort_keys=True
    )
    final = await invoke(second, "ORD1001")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not final.get("pending_confirmation")
    agent.run.assert_not_awaited()


@pytest.mark.parametrize("boundary", ["execute", "agent", "confirm", "durable"])
@pytest.mark.parametrize(
    "mutation", ["write", "complaint", "target", "user", "missing", "mode", "intents"]
)
async def test_policy_is_enforced_at_every_execution_boundary(
    boundary: str, mutation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from unittest.mock import AsyncMock, Mock

    from app.services.dialogue.nodes import NodeFactory
    from app.services.dialogue.state import DialogueState
    from app.services.dialogue.tools import ToolDefinition, ToolRegistry

    registry = ToolRegistry()
    handler = Mock(return_value={"status": "done"})
    for intent in ("query_order", "refund", "complaint"):
        registry.register(
            ToolDefinition(
                name=intent,
                intent=intent,
                description=intent,
                required_slots=["order_id"],
                handler=handler,
                requires_confirmation=intent == "refund",
            )
        )
    policy = _query_policy()
    task = (
        "complaint"
        if mutation == "complaint"
        else "refund"
        if mutation == "write"
        else "query_order"
    )
    args = {"order_id": "ORD2002" if mutation == "target" else "ORD1001"}
    if mutation == "mode":
        policy["mode"] = "unknown"
    if mutation == "intents":
        policy["intents"] = ["query_order", "refund"]
    state: DialogueState = {
        "intent": task,
        "user_id": 2 if mutation == "user" else 1,
        "session_id": 1,
        "message": "yes",
        "filled_slots": args,
        "request_policy": None if mutation == "missing" else policy,
        "request_policy_required": True,
        "pending_confirmation": {
            "intent": task,
            "args": args,
            "action_id": "pending",
            "staged_at": time.time(),
        },
    }
    agent = _forbidden_agent()
    factory = NodeFactory(RuleBasedIntentDetector(), None, registry, agent_service=agent)
    lookup = AsyncMock(side_effect=AssertionError("Denied policy reached ledger"))
    monkeypatch.setattr(registry, "lookup_action", lookup)
    result: dict[str, Any] | None
    if boundary == "execute":
        result = await factory.execute_tool_node(state)
    elif boundary == "agent":
        result = await factory.handle_agent_node(state)
    else:
        state["intent"] = "confirm"
        if boundary == "confirm":
            result = await factory._handle_meta_intent(state)
        else:
            result = await factory._handle_durable_confirmation(state, None)
        assert result is not None
    assert not result.get("pending_confirmation")
    assert result.get("admission_clarify") is True
    assert not result.get("task_executed")
    handler.assert_not_called()
    agent.run.assert_not_awaited()
    lookup.assert_not_awaited()


async def test_legacy_frame_remains_compatible_but_new_missing_policy_cannot_stage() -> None:
    from app.services.dialogue.nodes import NodeFactory
    from app.services.dialogue.state import DialogueState
    from app.services.dialogue.tools import ToolDefinition, ToolRegistry

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="refund",
            intent="refund",
            description="refund",
            required_slots=["order_id"],
            handler=lambda args: {"status": "done"},
            requires_confirmation=True,
        )
    )
    factory = NodeFactory(RuleBasedIntentDetector(), None, registry)
    legacy: DialogueState = {"intent": "refund", "filled_slots": {"order_id": "ORD1001"}}
    assert (await factory.execute_tool_node(legacy))["pending_confirmation"]
    legacy["request_policy_required"] = True
    denied = await factory.execute_tool_node(legacy)
    assert not denied.get("pending_confirmation") and denied.get("admission_clarify")


async def test_independent_queued_write_has_own_policy_and_confirmation() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If damaged, refund order ORD1001 because defective")
    staged = await invoke(graph, "yes; refund order ORD2002 because damaged")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert staged["request_policy"]["mode"] == "normal"
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD2002"
    assert not staged.get("pending_admission_request")
    await invoke(graph, "yes")
    await invoke(graph, "yes")
    assert [i for i, _ in calls] == ["query_order", "refund"]


async def test_nested_tasks_restore_their_own_policy_without_inheriting_a_read_grant() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    normal = await invoke(graph, "refund order ORD2002")
    normal_id = normal["request_policy"]["request_id"]
    await invoke(graph, "If damaged, refund because defective")
    read = await invoke(graph, "yes")
    read_id = read["request_policy"]["request_id"]
    assert normal_id != read_id
    interrupted = await invoke(graph, "what is your return policy?")
    policies = [frame["request_policy"] for frame in interrupted["state_stack"]]
    assert [p["mode"] for p in policies] == ["normal", "read_only"]
    resumed = await invoke(graph, "yes")
    assert resumed["request_policy"]["request_id"] == read_id
    await invoke(graph, "ORD1001")
    staged = await invoke(graph, "refund order ORD2002 because damaged")
    assert staged["request_policy"]["request_id"] == normal_id
    assert staged["request_policy"]["mode"] == "normal"
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD2002"
    await invoke(graph, "yes")
    assert [(i, a["order_id"]) for i, a in calls] == [
        ("query_order", "ORD1001"),
        ("refund", "ORD2002"),
    ]


async def test_missing_payload_after_checkpoint_resume_fails_closed() -> None:
    agent = _forbidden_agent()
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector(), agent_service=agent)
    await invoke(graph, "If damaged, refund because defective")
    await invoke(graph, "yes")
    interrupted = await invoke(graph, "what is your return policy?")
    frame = dict(interrupted["state_stack"][-1])
    frame.pop("request_policy")
    assert frame["request_policy_required"] is True
    await graph.aupdate_state({"configurable": {"thread_id": "queue"}}, {"state_stack": [frame]})
    result = await invoke(graph, "yes")
    assert result.get("admission_clarify") and not result.get("pending_confirmation")
    assert not calls
    agent.run.assert_not_awaited()


@pytest.mark.parametrize(
    "turn",
    [
        "yes, cancel",
        "确认，取消",
        "好的，取消",
        "yes，取消",
        "yes cancel",
        "确认 取消",
        "确认，取消吧",
        "好的 取消吧",
        "对，取消吧",
        "好的，算了",
        "是的，不办了",
        "取消，确认",
        "取消吧，确认",
        "取消，是的",
        "好的。取消吧",
    ],
)
async def test_cancel_command_with_an_acknowledgement_cancels(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # The two words tie in the rule leg and the tie went to "确认". The turn
    # then ran the refund the customer was cancelling.
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("state_stack")


@pytest.mark.parametrize(
    ("staging", "turn"),
    [
        ("Refund order ORD1001 because damaged", "yes, cancel"),
        ("Refund order ORD1001 because damaged", "okay, cancel it"),
        ("Return order ORD1001 because wrong size", "yes, cancel it"),
    ],
)
async def test_english_cancel_command_with_an_acknowledgement_cancels(
    staging: str, turn: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    await invoke(graph, turn)
    assert not calls


@pytest.mark.parametrize(
    ("staging", "turn", "yes", "intent", "order", "reason"),
    [
        (
            "退款 ORD1001，原因是损坏",
            "取消。退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "取消；退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "取消，然后退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "yes, cancel it and refund order ORD1002 because damaged",
            "yes",
            "refund",
            "ORD1002",
            "damaged",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "cancel it and refund order ORD1002 because broken",
            "yes",
            "refund",
            "ORD1002",
            "broken",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "取消订单 ORD1001，然后退货 ORD1002，原因是尺寸不合适",
            "确认",
            "return",
            "ORD1002",
            "尺寸不合适",
        ),
        (
            "Refund order ORD1001 because damaged",
            "Cancel the refund and return order ORD1002 because wrong size",
            "yes",
            "return",
            "ORD1002",
            "wrong size",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "no. Refund order ORD1002 because damaged",
            "yes",
            "refund",
            "ORD1002",
            "damaged",
        ),
    ],
)
async def test_cancel_with_a_new_write_stages_the_new_one_only(
    staging: str, turn: str, yes: str, intent: str, order: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The cancel is answered first, then the write asked for after it on the
    # same turn is staged in place of the cancelled one.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": order, "reason": reason}
    assert result["pending_confirmation"]["intent"] == intent
    # The cancelled write is neither staged nor parked.
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    done = await invoke(graph, yes)
    assert [(i, a["order_id"]) for i, a in calls] == [(intent, order)]
    assert not done.get("pending_confirmation")


@pytest.mark.parametrize(
    ("waiting", "turn", "expected"),
    [
        (None, "取消。查一下 ORD1002 到哪了", [("track_shipping", "ORD1002")]),
        (
            "退款 ORD1001，原因是损坏",
            "取消。查一下 ORD1002 到哪了",
            [("track_shipping", "ORD1002")],
        ),
        ("退款 ORD1001", "取消。查一下 ORD1002 到哪了", [("track_shipping", "ORD1002")]),
        ("查一下订单", "取消。查一下 ORD1002 到哪了", [("track_shipping", "ORD1002")]),
        (
            "退款 ORD1001，原因是损坏",
            "cancel it and check order ORD1002",
            [("query_order", "ORD1002")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "取消。查一下 ORD1002 到哪了，然后查订单 ORD1003",
            [("track_shipping", "ORD1002"), ("query_order", "ORD1003")],
        ),
    ],
)
async def test_cancel_with_a_lookup_runs_the_lookup(
    waiting: str | None, turn: str, expected: list[tuple[str, str]]
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    if waiting:
        await invoke(graph, waiting)
    result = await invoke(graph, turn)
    assert not result.get("pending_confirmation") and not result.get("pending_slots")
    assert not result.get("state_stack")
    assert [(i, a["order_id"]) for i, a in calls] == expected
    assert _cancelled_reply(result["response"])


async def test_cancel_with_a_request_keeps_older_suspended_tasks() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    await invoke(graph, "退货 ORD1003，原因是损坏")
    result = await invoke(graph, "取消。查一下 ORD1002 到哪了")
    assert [(i, a["order_id"]) for i, a in calls] == [("track_shipping", "ORD1002")]
    # The return is cancelled; the refund interrupted before it keeps waiting.
    assert not result.get("pending_confirmation") and not result.get("pending_slots")
    assert [
        (frame["intent"], frame["filled_slots"]["order_id"]) for frame in result["state_stack"]
    ] == [("refund", "ORD1001")]


async def test_cancel_still_discards_what_was_queued_before_it() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "退款 ORD1002，原因是损坏，然后查订单 ORD1003")
    assert staged["pending_confirmation"]["args"]["order_id"] == "ORD1002"
    assert [frame["intent"] for frame in staged["state_stack"]] == ["query_order"]
    result = await invoke(graph, "取消。退款 ORD1004，原因是损坏")
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1004", "reason": "损坏"}
    assert not result.get("state_stack")
    await invoke(graph, "确认")
    # The query of ORD1003 was queued before the cancel and leaves with the
    # refund it followed; the refund of ORD1004 was asked for after the cancel.
    assert [(i, a["order_id"]) for i, a in calls] == [("refund", "ORD1004")]


@pytest.mark.parametrize(
    "turn",
    ["查一下 ORD1002 到哪了，然后取消", "取消。查一下 ORD1002 到哪了。再取消"],
)
async def test_request_before_the_cancel_stays_vetoed(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # A cancel after a request retracts it; only what follows the cancel is kept.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    await invoke(graph, "yes")
    assert not calls


@pytest.mark.parametrize(
    ("staging", "turn", "yes", "intent", "order", "reason"),
    [
        # The rule leg reads the turn as the request alone: a comma keeps the
        # cancel word inside the request, and a decline word is no intent.
        (
            "退款 ORD1001，原因是损坏",
            "取消，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "不用了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "算了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "不用了。退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "那算了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "好的，不用了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        # A subject before the word changes nothing.
        (
            "退款 ORD1001，原因是损坏",
            "我不用了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        # A word of politeness before the word changes nothing.
        (
            "退款 ORD1001，原因是损坏",
            "谢谢，不用了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "谢谢，我不用了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "Refund order ORD1001 because it broke",
            "Thanks, forget it. Refund order ORD1002 because damaged",
            "confirm",
            "refund",
            "ORD1002",
            "damaged",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "谢谢你，不用了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "Refund order ORD1001 because it broke",
            "Please stop. Refund order ORD1002 because damaged",
            "confirm",
            "refund",
            "ORD1002",
            "damaged",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "不退了，改成退货 ORD1001，原因是损坏",
            "确认",
            "return",
            "ORD1001",
            "损坏",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "取消吧，退货 ORD1002，原因是尺寸不合适",
            "确认",
            "return",
            "ORD1002",
            "尺寸不合适",
        ),
        # A reason is still asked for the waiting write.
        (
            "退款 ORD1001",
            "不用了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        # A read is waiting for its order.
        (
            "查一下订单",
            "算了，退款 ORD1002，原因是损坏",
            "确认",
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "Refund order ORD1001 because damaged",
            "Never mind, refund order ORD1002 because broken",
            "yes",
            "refund",
            "ORD1002",
            "broken",
        ),
        (
            "Refund order ORD1001 because damaged",
            "Never mind. Refund order ORD1002 because broken",
            "yes",
            "refund",
            "ORD1002",
            "broken",
        ),
        (
            "Refund order ORD1001 because damaged",
            "Forget it. Return order ORD1002 because wrong size",
            "yes",
            "return",
            "ORD1002",
            "wrong size",
        ),
        (
            "退款 ORD1001，原因是损坏",
            "取消退款，改退货 ORD1002，原因是尺寸不合适",
            "确认",
            "return",
            "ORD1002",
            "尺寸不合适",
        ),
    ],
)
async def test_cancel_or_decline_clause_with_a_new_write_stages_the_new_one_only(
    staging: str, turn: str, yes: str, intent: str, order: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The waiting write is cancelled, not parked for a later resume, and the
    # write asked for after the cancel word is staged.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": order, "reason": reason}
    assert result["pending_confirmation"]["intent"] == intent
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    done = await invoke(graph, yes)
    assert [(i, a["order_id"]) for i, a in calls] == [(intent, order)]
    assert not done.get("pending_confirmation")


@pytest.mark.parametrize(
    ("waiting", "turn", "expected"),
    [
        (
            "退款 ORD1001，原因是损坏",
            "不用了，帮我查一下 ORD1002 到哪了",
            [("track_shipping", "ORD1002")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "不要了，帮我查一下 ORD1002 到哪了",
            [("track_shipping", "ORD1002")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "算了，帮我查一下 ORD1002 到哪了",
            [("track_shipping", "ORD1002")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "先不办了，查一下 ORD1002 到哪了",
            [("track_shipping", "ORD1002")],
        ),
        ("退款 ORD1001，原因是损坏", "取消，查订单 ORD1002", [("query_order", "ORD1002")]),
        ("退款 ORD1001，原因是损坏", "不用了，另外查订单 ORD1003", [("query_order", "ORD1003")]),
        ("退款 ORD1001", "算了，查一下 ORD1002 到哪了", [("track_shipping", "ORD1002")]),
        (
            "Refund order ORD1001 because damaged",
            "Never mind. Track order ORD1002",
            [("track_shipping", "ORD1002")],
        ),
    ],
)
async def test_cancel_or_decline_clause_with_a_lookup_runs_the_lookup(
    waiting: str, turn: str, expected: list[tuple[str, str]]
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, waiting)
    result = await invoke(graph, turn)
    # The cancelled write is gone; the reply says so before the answer.
    assert not result.get("pending_confirmation") and not result.get("pending_slots")
    assert not result.get("state_stack")
    assert [(i, a["order_id"]) for i, a in calls] == expected
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    ("staging", "turn", "expected"),
    [
        # What follows the cancel word is no request.
        ("退款 ORD1001，原因是损坏", "不用了，我再想想", "parked"),
        ("退款 ORD1001", "算了，ORD1002", "cancelled"),
        # The negation says the waiting write stays.
        ("退款 ORD1001，原因是损坏", "不取消，退款 ORD1002，原因是损坏", "staged"),
        ("退款 ORD1001，原因是损坏", "别取消，退款 ORD1002，原因是损坏", "staged"),
        # The decline word is no clause of its own.
        ("退款 ORD1001，原因是损坏", "不用了会怎么样", "parked"),
    ],
)
async def test_no_request_after_the_cancel_clause_leaves_the_turn_as_read(
    staging: str, turn: str, expected: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    assert not calls
    assert not result.get("pending_slots")
    if expected == "staged":
        assert result["pending_confirmation"]["args"]["order_id"] == "ORD1002"
        assert not _cancelled_reply(result["response"])
    elif expected == "parked":
        assert not result.get("pending_confirmation")
        assert not _cancelled_reply(result["response"])
    else:
        assert not result.get("pending_confirmation")
        assert _cancelled_reply(result["response"])
    # The waiting refund is parked or gone, never staged behind the new one.
    assert [frame.get("intent") for frame in result.get("state_stack") or []] == (
        [] if expected == "cancelled" else ["refund"]
    )


async def test_cancel_clause_with_nothing_waiting_stages_the_request_alone() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "不用了，退款 ORD1002，原因是损坏")
    assert result["pending_confirmation"]["args"] == {
        "order_id": "ORD1002",
        "reason": "损坏",
    }
    assert not result.get("state_stack") and not calls
    assert not _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    ("staging", "turn"),
    [
        ("退款 ORD1001，原因是损坏", "我退货了，取消"),
        ("退款 ORD1001，原因是损坏", "我已经退货了，取消退款"),
        ("退款 ORD1001，原因是损坏", "我退货了，取消吧"),
        ("退款 ORD1001，原因是损坏", "货我已经退回去了，取消退款"),
        ("退款 ORD1001，原因是损坏", "之前退过货了，取消吧"),
        ("退款 ORD1001，原因是损坏", "我昨天退货了，算了"),
        ("退款 ORD1001，原因是损坏", "我已经退货了，不用退款了"),
        ("Refund order ORD1001 because damaged", "I already returned it, cancel the refund"),
        ("Refund order ORD1001 because damaged", "I returned the item, cancel it"),
        ("Refund order ORD1001 because damaged", "I returned order ORD1001, cancel"),
        ("Refund order ORD1001 because damaged", "I already returned it, never mind"),
        # A staged return, an open order prompt and an open reason prompt.
        ("退货 ORD1002，原因是尺寸不合适", "我已经退货了，取消"),
        ("查订单", "我退货了，取消吧"),
        ("退款 ORD1001", "我退货了，取消吧"),
    ],
)
async def test_a_history_statement_that_closes_with_a_cancel_cancels_what_waits(
    staging: str, turn: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The closing clause withdraws what waits. Read as the statement of the
    # past alone, the turn asked its question and left the write armed.
    assert not calls
    assert not result.get("pending_confirmation") and not result.get("pending_slots")
    assert not result.get("pending_admission_request") and not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    assert "已经办理过" not in result["response"] and "already done" not in result["response"]


async def test_a_closing_cancel_withdraws_the_proposed_status_check() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, "我退货了吗")
    assert first.get("pending_admission_request")
    result = await invoke(graph, "我退货了，取消")
    assert not calls
    assert not result.get("pending_admission_request")
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    "turn", ["我退货了，取消", "我退货了，取消，谢谢", "I already returned it, cancel it, thanks"]
)
async def test_a_history_statement_that_closes_with_a_cancel_asks_on_a_first_turn(
    turn: str,
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # Nothing waits to withdraw: the statement of the past asks its question.
    assert not calls and not _cancelled_reply(result["response"])
    assert "已经办理过" in result["response"] or "already done" in result["response"]


@pytest.mark.parametrize(
    "turn",
    [
        # A question about the past is no command.
        "我退货了，取消了吗",
        "我退货了，取消可以吗",
        "I already returned it, can I cancel",
        # The negation says the waiting write stays.
        "我退货了，别取消",
        "I already returned it, do not cancel it",
    ],
)
async def test_a_history_statement_that_closes_with_no_cancel_cancels_nothing(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    assert not calls and not _cancelled_reply(result["response"])


async def test_a_history_statement_with_a_request_after_it_serves_the_request() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, "我退货了，查一下 ORD1002 到哪了")
    # The turn holds a request: it is read as detected, and the waiting
    # refund is parked behind the lookup, not withdrawn.
    assert [(i, a["order_id"]) for i, a in calls] == [("track_shipping", "ORD1002")]
    assert not _cancelled_reply(result["response"])
    assert [frame.get("intent") for frame in result.get("state_stack") or []] == ["refund"]


@pytest.mark.parametrize(
    ("staging", "turn", "reason"),
    [
        ("退货 ORD1001", "尺寸不合适，不换了", "尺寸不合适，不换了"),
        ("退款 ORD1001", "东西坏了，不退了", "东西坏了，不退了"),
    ],
)
async def test_a_reason_that_ends_in_a_decline_word_is_still_the_reason(
    staging: str, turn: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # What stands before the decline word is a reason, not a statement of the
    # past: the write is staged with it.
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    assert not calls and not _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    "turn", ["yes, cancel", "yes，取消", "确认，取消", "好的，取消", "yes cancel"]
)
async def test_cancel_command_with_an_acknowledgement_beats_the_proposed_read(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    result = await invoke(graph, turn)
    # One span, so the acknowledgement authorised the status check instead.
    assert not calls and not result.get("pending_admission_request")
    await invoke(graph, "yes")
    assert not calls


@pytest.mark.parametrize(
    "turn", ["好的，我再想想", "确认，等一下", "yes, wait", "好的，稍等", "好的。我再想想"]
)
async def test_waiting_write_is_not_run_by_an_acknowledgement_with_other_words(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # "好的" scored as the confirmation the template asks for, and the words
    # after it asked to wait.
    assert not calls
    assert result["pending_confirmation"]["args"] == staged["pending_confirmation"]["args"]
    assert "confirm" in result["response"].lower() or "请回复「确认」" in result["response"]
    done = await invoke(graph, "确认")
    assert [(i, a["order_id"]) for i, a in calls] == [("refund", "ORD1001")]
    assert not done.get("pending_confirmation")


@pytest.mark.parametrize("turn", ["好的，取消成功了吗", "是的，取消了吗", "好的。取消成功了吗"])
async def test_acknowledged_history_question_keeps_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    assert not calls and result.get("admission_clarify")
    assert result["pending_confirmation"]["args"] == staged["pending_confirmation"]["args"]
    assert "之前已经办理过" in result["slot_prompt"]
    cancelled = await invoke(graph, "取消")
    assert not calls and not cancelled.get("pending_confirmation")


@pytest.mark.parametrize(
    "turn",
    [
        "确认",
        "好的",
        "确认吧",
        "确认，谢谢",
        "是的，确认",
        "确认，执行",
        "yes",
        "yes please",
        "yes, go ahead",
        "confirm",
    ],
)
async def test_acknowledgement_words_alone_still_run_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    assert [(i, a["order_id"]) for i, a in calls] == [("refund", "ORD1001")]
    assert not result.get("pending_confirmation")


async def test_acknowledgement_before_a_request_still_runs_the_waiting_write() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, "确认；然后查一下 ORD1002 到哪了")
    assert [(i, a["order_id"]) for i, a in calls][:1] == [("refund", "ORD1001")]
    assert not result.get("pending_confirmation")


@pytest.mark.parametrize(
    "turn",
    [
        "confirm please",
        "confirmed",
        "sure",
        "okay",
        "yep",
        "I confirm",
        "please confirm",
        "OK. Do it.",
        "好的没问题",
        "好的，麻烦你了",
    ],
)
async def test_acknowledgement_words_the_rule_leg_does_not_list_still_run_the_waiting_write(
    turn: str,
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    # Unknown, the turn parked the write as an interrupted task.
    result = await invoke(graph, turn)
    assert [(i, a["order_id"]) for i, a in calls] == [("refund", "ORD1001")]
    assert not result.get("pending_confirmation")


async def test_acknowledgement_word_answers_the_proposed_status_check() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款到账了吗 ORD1001")
    result = await invoke(graph, "confirmed")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not result.get("pending_admission_request")


@pytest.mark.parametrize(
    ("staging", "turn"),
    [
        # A word that asks to hold, as beside a write that waits.
        ("If the item is damaged, refund order ORD1001 because defective", "yes, wait"),
        (
            "If the item is damaged, refund order ORD1001 because defective",
            "yes, hold on",
        ),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "可以，等一下"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "好的，我再想想"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "确认，等一下"),
        # The check proposed over a statement of the past.
        ("我上周退货了 ORD1001", "yes, wait"),
        ("我上周退货了 ORD1001", "好的，稍等"),
    ],
)
async def test_waiting_check_is_not_run_by_an_acknowledgement_with_other_words(
    staging: str, turn: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    asked = await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The word scored as the answer, and what followed it asked to hold.
    assert not calls
    proposal = result.get("pending_admission_request") or {}
    first = asked.get("pending_admission_request") or {}
    assert proposal.get("query") == first.get("query")
    assert proposal.get("verdict") == first.get("verdict")
    # The question is put again; the word alone runs the check.
    assert result.get("admission_clarify")
    done = await invoke(graph, "yes")
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not done.get("pending_admission_request")


@pytest.mark.parametrize("turn", ["好的，取消成功了吗", "是的。退货成功了吗"])
async def test_question_about_the_past_beside_the_word_runs_the_proposed_check(
    turn: str,
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "我上周退货了 ORD1001")
    result = await invoke(graph, turn)
    # The check answers the question, where beside a write it cannot.
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not result.get("pending_admission_request")


@pytest.mark.parametrize(
    "turn",
    [
        "yes please",
        "yes, thanks",
        "please yes",
        "sure, please",
        "yes, go ahead",
        "yes, please do",
        "Yes.",
        "okay yes",
        "嗯，可以",
        "确认，谢谢",
    ],
)
async def test_acknowledgement_with_politeness_still_runs_the_proposed_check(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    result = await invoke(graph, turn)
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert not result.get("pending_admission_request")


def _cancelled_reply(response: str) -> bool:
    # The reply follows the language of the turn.
    return "已取消" in response or "has been cancelled" in response


def _denied_reply(response: str) -> bool:
    # The reply to the denial of a proposed check follows the turn as well.
    return "Okay, cancelled." in response or "已取消" in response


@pytest.mark.parametrize(
    "turn",
    [
        "不用了",
        "不要了",
        "不退了",
        "不退款了",
        "不需要了",
        "确认，不用了",
        "取消，不用了",
        "不用了，取消",
        "确认，不要了",
        "算了，不退了",
        "不用了，谢谢",
        "谢谢，不用了",
        "还是不用了",
        "暂时不用了",
        "不，不用了",
        "never mind",
        "forget it",
        "yes, forget it",
        # English: read unknown, the words parked the write, and a later
        # "confirm" ran it.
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
        # A lead between the subject and the word, politeness before the
        # English words, the thing the words name.
        "我先不用了",
        "Please stop.",
        "Thanks, I changed my mind.",
        "谢谢你，不用了",
        "stop the refund",
        "don't do it",
        # The lead "那么", politeness glued to the word, the English lead
        # without a sentence end.
        "那么不用了",
        "好的谢谢你，不用了",
        "Thanks! Stop.",
    ],
)
async def test_decline_words_cancel_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # The blocked span left the turn unknown and the write stayed armed.
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    "turn",
    [
        "yes, cancel the refund",
        "Yes. Cancel the refund.",
        "please cancel the refund",
        "no, cancel the refund",
        "nope, cancel the refund",
        "sure, cancel it",
        "no, cancel it, thanks",
        "Yes, please cancel the refund",
        "yes cancel the refund",
        "please cancel my order",
        "yes, cancel my order",
        "no, cancel my order",
    ],
)
async def test_cancel_command_after_a_lead_withdraws_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "Refund order ORD1001 because damaged")
    result = await invoke(graph, turn)
    # The rule leg read the request the command names. The write stayed
    # armed, or a new frame opened over it, and the next "confirm" ran what
    # was being cancelled.
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    await invoke(graph, "confirm")
    assert not calls


@pytest.mark.parametrize(
    ("first", "turn"),
    [
        # The reason is asked.
        ("Refund order ORD1001", "no, cancel the refund"),
        ("Refund order ORD1001", "yes, cancel it"),
        # The order number is asked.
        ("I want a refund", "no, cancel the refund"),
        ("I want a refund", "please cancel the refund"),
        ("I want a refund", "no, cancel my order"),
        # The English command names the return of a Chinese task.
        ("退货 ORD1001", "ok, cancel the return"),
    ],
)
async def test_cancel_command_after_a_lead_cancels_the_open_task(first: str, turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize("turn", ["yes, cancel the refund", "no, cancel it"])
async def test_cancel_command_after_a_lead_withdraws_the_proposed_check(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    result = await invoke(graph, turn)
    assert not calls and not result.get("pending_admission_request")
    assert _cancelled_reply(result["response"])
    await invoke(graph, "yes")
    assert not calls


@pytest.mark.parametrize(
    "turn",
    [
        "no, forget it",
        "no, never mind",
        "no, stop",
        "no, don't bother",
        "no, leave it",
        "no, scratch that",
        "no, I changed my mind",
        "no, don't do it",
        "no, not anymore",
        "nope, forget it",
        "nah, stop",
        "No. Stop.",
        # The reason of the item withdraws the write at this prompt.
        "no, no longer need it",
        "nope, I don't want it anymore",
        # The Chinese word behind a refusal that is not its own lead.
        "不是，算了",
        # The reason of the item withdraws the write at this prompt.
        "不，不要了",
        "不是，不需要了",
    ],
)
async def test_refusal_before_a_decline_word_withdraws_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "Refund order ORD1001 because damaged")
    result = await invoke(graph, turn)
    # The refusal was the rule leg's verdict, or the turn was unknown. The
    # write was withdrawn as a denial, stayed armed or was parked; in the
    # last two cases the next "confirm" ran it.
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    await invoke(graph, "confirm")
    assert not calls


@pytest.mark.parametrize(
    ("first", "turn"),
    [
        # The reason is asked.
        ("Refund order ORD1001", "no, forget it"),
        ("Refund order ORD1001", "no, never mind"),
        ("Refund order ORD1001", "no, stop"),
        ("Refund order ORD1001", "no, I changed my mind"),
        ("Refund order ORD1001", "不是，算了"),
        # The order number is asked.
        ("I want a refund", "no, forget it"),
        ("I want a refund", "nope, never mind"),
        ("I want a refund", "nah, stop"),
        ("I want a refund", "no, no longer need it"),
        ("因为太重了我想换货", "no, stop"),
    ],
)
async def test_refusal_before_a_decline_word_cancels_the_open_task(first: str, turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # At the reason prompt the words were filed as the reason of a staged
    # write; at the order prompt the question was asked again.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize("turn", ["no, forget it", "no, never mind", "nope, stop"])
async def test_refusal_before_a_decline_word_withdraws_the_proposed_check(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    result = await invoke(graph, turn)
    assert not calls and not result.get("pending_admission_request")
    assert _cancelled_reply(result["response"])
    await invoke(graph, "yes")
    assert not calls


@pytest.mark.parametrize("turn", ["no", "no, no"])
async def test_bare_refusal_keeps_its_verdict_beside_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "Refund order ORD1001 because damaged")
    result = await invoke(graph, turn)
    # The refusal alone is no decline word: it stays the denial of the write.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert result["intent"] == "deny"


@pytest.mark.parametrize(
    ("staging", "turn", "follow_up"),
    [
        # The refusal in a word the rule leg does not read: the turn was
        # unknown, the write was parked under a note that invited "confirm",
        # and it was staged again.
        ("Refund order ORD1001 because damaged", "nope", "confirm"),
        ("Refund order ORD1001 because damaged", "nah", "confirm"),
        ("Refund order ORD1001 because damaged", "Nope.", "confirm"),
        ("Refund order ORD1001 because damaged", "nope, thanks", "confirm"),
        ("退款 ORD1001，原因是损坏", "不", "确认"),
        ("退货 ORD1002，原因是尺寸不合适", "不，谢谢", "确认"),
        # A refusal before an acknowledgement word refuses all the same.
        ("Refund order ORD1001 because damaged", "nope, sure", "confirm"),
    ],
)
async def test_bare_refusal_in_other_words_withdraws_the_waiting_write(
    staging: str, turn: str, follow_up: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # It is the denial "no" is: the write is withdrawn, not parked.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert result["intent"] == "deny"
    assert _cancelled_reply(result["response"])
    await invoke(graph, follow_up)
    assert not calls


@pytest.mark.parametrize("turn", ["nope", "nah", "不"])
async def test_bare_refusal_in_other_words_withdraws_the_proposed_check(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    result = await invoke(graph, turn)
    # The check was dropped behind an empty answer; the refusal is its
    # denial, and the reply is the one "no" gets.
    assert not calls and not result.get("pending_admission_request")
    assert result["intent"] == "deny" and _denied_reply(result["response"])
    await invoke(graph, "yes")
    assert not calls


@pytest.mark.parametrize(
    ("staging", "turn", "read"),
    [
        # A turn that states no answer.
        ("If the item is damaged, refund order ORD1001 because defective", "not sure", "call"),
        ("If the item is damaged, refund order ORD1001 because defective", "I don't know", "call"),
        ("If the item is damaged, refund order ORD1001 because defective", "idk", "call"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "不知道", "call"),
        ("If the item is damaged, refund order ORD1001 because defective", "无所谓", "call"),
        # A cancel the turn denies.
        (
            "If the item is damaged, refund order ORD1001 because defective",
            "don't cancel it",
            "call",
        ),
        (
            "If the item is damaged, refund order ORD1001 because defective",
            "never cancel it",
            "call",
        ),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "别取消", "call"),
        (
            "If the item is damaged, refund order ORD1001 because defective",
            "I did not say to cancel it",
            "call",
        ),
        # Politeness, thanks and the words that ask to go on answer as little.
        # The reply to them was empty.
        ("If the item is damaged, refund order ORD1001 because defective", "thanks", "call"),
        ("If the item is damaged, refund order ORD1001 because defective", "please", "call"),
        ("If the item is damaged, refund order ORD1001 because defective", "continue", "call"),
        ("If the item is damaged, refund order ORD1001 because defective", "thank you", "call"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "谢谢", "call"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "多谢", "call"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "谢谢你", "call"),
        # The status check proposed over a statement of the past asks for the
        # order once it is accepted.
        ("I returned it yesterday, cancel the refund", "don't know", "order"),
        ("我昨天已经退货了，取消退款", "不知道", "order"),
    ],
)
async def test_a_turn_that_answers_neither_way_keeps_the_proposed_check(
    staging: str, turn: str, read: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The proposal was dropped behind an empty answer, and the "yes" after it
    # confirmed nothing.
    assert not calls
    proposal = result.get("pending_admission_request") or {}
    asked = first.get("pending_admission_request") or {}
    assert proposal.get("query") == asked.get("query")
    assert proposal.get("verdict") == asked.get("verdict")
    # The question is put again.
    assert result.get("admission_clarify")
    after = await invoke(graph, "yes")
    assert after["intent"] == "query_order"
    if read == "call":
        assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    else:
        assert not calls and after.get("pending_slots") == ["order_id"]


@pytest.mark.parametrize(
    ("turn", "reason"),
    [
        # The open prompt takes its answer.
        ("我没说要取消，原因是损坏", "损坏"),
        # With no answer on it, the open prompt is put again.
        ("不知道", None),
    ],
)
async def test_a_turn_that_answers_neither_way_leaves_an_open_prompt_its_own(
    turn: str, reason: str | None
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001")
    await invoke(graph, "如果物品损坏，退款 ORD1002，原因是缺陷")
    result = await invoke(graph, turn)
    assert not calls
    # The check that was proposed gives way to the question that was open.
    assert not result.get("pending_admission_request")
    if reason is None:
        assert result.get("pending_slots") == ["reason"]
    else:
        assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}


@pytest.mark.parametrize("turn", ["not sure", "don't know", "不知道", "请问", "问一下", "请问？"])
async def test_a_turn_without_an_answer_keeps_the_waiting_write_parked(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "Refund order ORD1001 because damaged")
    result = await invoke(graph, turn)
    # It states no refusal: the write is parked as by any other turn, and
    # the acknowledgement only puts its question again.
    assert not calls and not result.get("pending_confirmation")
    assert len(result.get("state_stack") or []) == 1
    after = await invoke(graph, "confirm")
    assert not calls and after.get("pending_confirmation")


@pytest.mark.parametrize("turn", ["不用了", "不用了，取消", "确认，不用了", "never mind"])
async def test_decline_words_withdraw_the_proposed_status_check(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "If the item is damaged, refund order ORD1001 because defective")
    result = await invoke(graph, turn)
    assert not calls and not result.get("pending_admission_request")
    assert _cancelled_reply(result["response"])
    await invoke(graph, "yes")
    assert not calls


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        # Asked for in English. The rule leg reads the thing that is waiting,
        # and the word after the question ran the write.
        ("退款 ORD1001，原因是损坏", "can I cancel the refund?", "确认"),
        ("退款 ORD1001，原因是损坏", "would you cancel the refund", "确认"),
        ("退款 ORD1001，原因是损坏", "Will you cancel the refund for me?", "确认"),
        ("退款 ORD1001，原因是损坏", "okay, can I cancel the refund?", "确认"),
        ("退款 ORD1001，原因是损坏", "can you cancel the refund for me?", "确认"),
        ("退款 ORD1001，原因是损坏", "could you cancel the refund", "确认"),
        ("退款 ORD1001，原因是损坏", "can I cancel the refund", "yes"),
        ("Refund order ORD1001 because damaged", "can I cancel the refund?", "confirm"),
        (
            "Refund order ORD1001 because damaged",
            "could you cancel the refund",
            "confirm",
        ),
        # Asked for in Chinese.
        ("退款 ORD1001，原因是损坏", "我可以取消这个退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "可以取消退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款可以吗", "确认"),
        ("退款 ORD1001，原因是损坏", "可以帮我取消退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "麻烦取消退款", "确认"),
        ("退款 ORD1001，原因是损坏", "退款能取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "这个退款可以取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "请问可以取消退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "我想取消这个退款", "确认"),
        ("退款 ORD1001，原因是损坏", "我想取消退款，可以吗", "确认"),
        ("退款 ORD1001，原因是损坏", "那我能取消这个退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "我还是取消退款吧", "确认"),
        ("退款 ORD1001，原因是损坏", "是否可以取消退款", "确认"),
        ("退款 ORD1001，原因是损坏", "帮我取消 ORD1001 的退款", "确认"),
        ("退款 ORD1001，原因是损坏", "我不想退款了，可以取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "退款可以取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "我的订单可以取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款一下", "确认"),
        ("退款 ORD1001，原因是损坏", "我需要取消退款", "确认"),
        ("退款 ORD1001，原因是损坏", "帮我取消一下退款", "确认"),
        # What is cancelled comes first, after a lead.
        ("退款 ORD1001，原因是损坏", "那退款可以取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "请问退款可以取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "请问退款 ORD1002 可以取消吗", "确认"),
        # A return that waits, named "退货" or "换货".
        ("退货 ORD1001，原因是损坏", "可以取消吗", "确认"),
        ("退货 ORD1001，原因是损坏", "退货可以取消吗", "确认"),
        ("退货 ORD1001，原因是损坏", "换货可以取消吗", "确认"),
        ("退货 ORD1001，原因是损坏", "退换货可以取消吗", "确认"),
        ("退货 ORD1001，原因是损坏", "取消换货", "确认"),
        # Asked for with "还", "现在" or "方便".
        ("退款 ORD1001，原因是损坏", "还能取消退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "现在还能取消退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "退款还能取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "退款现在还能取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "ORD1001 的退款还能取消吗", "确认"),
        ("退款 ORD1001，原因是损坏", "还可以取消这个退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "方便取消退款吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款方便吗", "确认"),
        ("退款 ORD1001，原因是损坏", "退款方便取消吗", "确认"),
        # Asked for in English, with "still" and "now".
        ("退款 ORD1001，原因是损坏", "can I still cancel the refund?", "确认"),
        ("退款 ORD1001，原因是损坏", "can I now cancel the refund?", "确认"),
        ("退款 ORD1001，原因是损坏", "could you cancel the refund now?", "确认"),
        # The passive form asks the same.
        ("退款 ORD1001，原因是损坏", "can the refund be cancelled?", "确认"),
        ("退款 ORD1001，原因是损坏", "could the refund be cancelled", "确认"),
        ("退款 ORD1001，原因是损坏", "can my refund still be cancelled?", "确认"),
        ("退款 ORD1001，原因是损坏", "is it ok to cancel the refund?", "确认"),
        ("退款 ORD1001，原因是损坏", "would it be alright to cancel the refund?", "确认"),
        # A return that waits, asked for with "还".
        ("退货 ORD1001，原因是损坏", "换货还能取消吗", "确认"),
        ("退货 ORD1001，原因是损坏", "还能取消退货吗", "确认"),
    ],
)
async def test_a_cancel_that_is_asked_for_withdraws_the_waiting_write(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # Nothing ran, and nothing is left for the word to run.
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    after = await invoke(graph, word)
    assert not calls and not after.get("pending_confirmation")


@pytest.mark.parametrize("turn", ["能不能取消", "可不可以取消", "需不需要取消"])
async def test_a_cancel_asked_as_a_question_of_ability_cancels(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # The "不" of the question form was read as the denial of the cancel: the
    # turn was empty and the write was parked for the next "确认".
    assert not calls
    assert not result.get("pending_confirmation")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    after = await invoke(graph, "确认")
    assert not calls and not after.get("pending_confirmation")


@pytest.mark.parametrize(
    ("waiting", "turn"),
    [
        ("退款 ORD1001", "我可以取消吗"),
        ("退款 ORD1001", "可以取消退款吗"),
        ("退款 ORD1001", "取消退款可以吗"),
        ("退款 ORD1001", "麻烦取消退款"),
        ("退款 ORD1001", "我想取消这个退款"),
        ("退款 ORD1001", "can I cancel the refund?"),
        ("我想要退款", "可以取消吗"),
        ("退货 ORD1001", "可以取消吗"),
        ("退货 ORD1001", "退货可以取消吗"),
        ("退货 ORD1001", "换货可以取消吗"),
        ("退货 ORD1001", "取消换货"),
        # Asked for with "还".
        ("退货 ORD1001", "还可以取消吗"),
        ("我想要退款", "还能取消吗"),
        ("退款 ORD1001", "退款还能取消吗"),
    ],
)
async def test_a_cancel_that_is_asked_for_withdraws_the_task_at_an_open_prompt(
    waiting: str, turn: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, waiting)
    result = await invoke(graph, turn)
    # The question was filed as the answer of the prompt, which was put again.
    assert not calls
    assert not result.get("pending_slots")
    assert not result.get("state_stack")
    assert _cancelled_reply(result["response"])
    after = await invoke(graph, "确认")
    assert not calls and not after.get("pending_slots")


@pytest.mark.parametrize(
    "turn",
    [
        "can I cancel the refund?",
        "可以取消退款吗",
        "麻烦取消退款",
        "退款能取消吗",
        "我不想退款了，可以取消吗",
        # Asked for with "还"; asked of the passive form.
        "退款还能取消吗",
        "can the refund be cancelled?",
    ],
)
async def test_a_cancel_that_is_asked_for_withdraws_the_proposed_check(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "如果物品损坏，退款 ORD1001，原因是缺陷")
    result = await invoke(graph, turn)
    # The proposal made way for a refund task of the customer's own.
    assert not calls and not result.get("pending_admission_request")
    assert not result.get("pending_slots")
    assert _cancelled_reply(result["response"])
    after = await invoke(graph, "yes")
    assert not calls and not after.get("pending_admission_request")


@pytest.mark.parametrize(
    ("staging", "turn", "expected"),
    [
        (
            "退款 ORD1001，原因是损坏",
            "可以取消吗，另外查一下 ORD1002",
            [("query_order", "ORD1002")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "退款能取消吗，另外查一下 ORD1002",
            [("query_order", "ORD1002")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "我想取消退款，另外查一下 ORD1002",
            [("query_order", "ORD1002")],
        ),
        (
            "Refund order ORD1001 because damaged",
            "can I cancel it, track order ORD1002",
            [("track_shipping", "ORD1002")],
        ),
    ],
)
async def test_a_cancel_that_is_asked_for_with_a_lookup_runs_the_lookup(
    staging: str, turn: str, expected: list[tuple[str, str]]
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The write stayed armed behind the lookup; the "确认" after it ran both.
    assert not result.get("pending_confirmation") and not result.get("state_stack")
    assert [(name, args["order_id"]) for name, args in calls] == expected
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        ("退款 ORD1001，原因是损坏", "怎么取消退款", "确认"),
        ("退款 ORD1001，原因是损坏", "退款要怎么取消", "确认"),
        ("退款 ORD1001，原因是损坏", "is it possible to cancel the refund", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款要多久", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款多久到账", "确认"),
        ("退款 ORD1001，原因是损坏", "请问退款怎么取消", "确认"),
        ("退款 ORD1001，原因是损坏", "请问怎么取消退款", "确认"),
        ("Refund order ORD1001 because damaged", "how do I cancel", "confirm"),
    ],
)
async def test_a_question_how_to_cancel_keeps_the_waiting_write_parked(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The question is answered; the write waits behind it.
    assert not calls and not result.get("pending_confirmation")
    assert len(result.get("state_stack") or []) == 1
    after = await invoke(graph, word)
    assert not calls and after.get("pending_confirmation")


# The query of the knowledge lane for a question about the policy of the task:
# the question alone where words that only introduce it open the turn (an
# acknowledgement, politeness, a filler, a word of asking or of apology). A
# turn that is not in the table is asked for as typed.
_ASKED_QUERY = {
    "please, is there a cancellation fee?": "is there a cancellation fee?",
    "thanks, is there a cancellation fee?": "is there a cancellation fee?",
    "go ahead, is there a cancellation fee?": "is there a cancellation fee?",
    "well, is there a cancellation fee?": "is there a cancellation fee?",
    "好的，退款流程是什么": "退款流程是什么",
    "好的，取消退款要收费吗": "取消退款要收费吗",
    "是的，取消退款要收费吗": "取消退款要收费吗",
    "please, does the refund cost anything?": "does the refund cost anything?",
    "okay, is there a cancellation fee?": "is there a cancellation fee?",
    "yes; is there a cancellation fee?": "is there a cancellation fee?",
    "yeah, does the refund cost anything?": "does the refund cost anything?",
    "请问，退款流程是什么": "退款流程是什么",
    "请问一下，退款要手续费吗": "退款要手续费吗",
    "请问，取消订单要收费吗": "取消订单要收费吗",
    "问一下，退款要手续费吗": "退款要手续费吗",
    "想问一下，退款流程是什么": "退款流程是什么",
    "我想问一下，退款流程是什么": "退款流程是什么",
    "麻烦问一下，退款要手续费吗": "退款要手续费吗",
    "不好意思，退款流程是什么": "退款流程是什么",
    "打扰一下，退款要手续费吗": "退款要手续费吗",
    "对了，退款要手续费吗": "退款要手续费吗",
    "excuse me, is there a cancellation fee?": "is there a cancellation fee?",
    "may I ask, does the refund cost anything?": "does the refund cost anything?",
    "can I ask, is there a cancellation fee?": "is there a cancellation fee?",
    "I'd like to ask, is there a cancellation fee?": "is there a cancellation fee?",
    "I was wondering, does the refund cost anything?": "does the refund cost anything?",
    "quick question: does the refund cost anything?": "does the refund cost anything?",
    "确认，取消退款要收费吗": "取消退款要收费吗",
    "嗯，退款流程是什么": "退款流程是什么",
    "yes, is there a cancellation fee?": "is there a cancellation fee?",
    "yes; what is your return policy?": "what is your return policy?",
    "so is there a cancellation fee?": "is there a cancellation fee?",
    "是的，退款流程是什么": "退款流程是什么",
    "yes. is there a cancellation fee?": "is there a cancellation fee?",
    "yes; does the refund cost anything?": "does the refund cost anything?",
    "可以的，取消退款要收费吗": "取消退款要收费吗",
    "嗯，退款要手续费吗": "退款要手续费吗",
    "yes; 取消退款要收费吗": "取消退款要收费吗",
    "请问，取消退款要收费吗": "取消退款要收费吗",
    "不好意思，取消退款有手续费吗": "取消退款有手续费吗",
    "excuse me, does the refund cost anything?": "does the refund cost anything?",
    # The rule leg takes the word of asking off a how-to question itself.
    "请问，怎么退货": "怎么退货",
    "请问一下，怎么退货": "怎么退货",
    "请问，退款要多久": "退款要多久",
    "请问一下，怎么取消退款": "怎么取消退款",
    "我想问一下，怎么退货": "怎么退货",
    "麻烦请问一下，怎么退货": "怎么退货",
    "嗯，请问，怎么退货": "怎么退货",
    "不好意思，请问，怎么退货": "怎么退货",
    "好的，请问，怎么退货": "怎么退货",
    "好的，请问，退款要多久": "退款要多久",
}


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        # The fee, the process and the effect of the cancel.
        ("退款 ORD1001，原因是损坏", "取消退款要收费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款有手续费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款免费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款流程是什么", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款麻烦吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款有什么影响吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款之后还能再退吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消退款能退多少钱", "确认"),
        # What is cancelled comes first.
        ("退款 ORD1001，原因是损坏", "退款取消要收费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "退款取消了要收费吗", "确认"),
        # The action itself.
        ("退款 ORD1001，原因是损坏", "退款要收费吗", "确认"),
        ("退货 ORD1001，原因是损坏", "退货要收费吗", "确认"),
        # An acknowledgement opens the turn: the question is answered and the
        # write waits for the word alone, as behind the how-to question.
        ("退款 ORD1001，原因是损坏", "好的，取消退款要收费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "确认，取消退款要收费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "是的，取消退款要收费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "嗯，退款流程是什么", "确认"),
        ("退款 ORD1001，原因是损坏", "okay, is there a cancellation fee?", "confirm"),
        ("退款 ORD1001，原因是损坏", "yes, is there a cancellation fee?", "confirm"),
        ("退款 ORD1001，原因是损坏", "yes; is there a cancellation fee?", "confirm"),
        ("退款 ORD1001，原因是损坏", "yes; what is your return policy?", "confirm"),
        ("退款 ORD1001，原因是损坏", "please, is there a cancellation fee?", "confirm"),
        ("退款 ORD1001，原因是损坏", "well, is there a cancellation fee?", "confirm"),
        ("退款 ORD1001，原因是损坏", "so is there a cancellation fee?", "confirm"),
        # Read as the cancel command: the question withdrew the write.
        ("退款 ORD1001，原因是损坏", "取消订单有手续费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消它要收费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "取消可以退多少钱", "确认"),
        # Asked in English.
        ("退款 ORD1001，原因是损坏", "are there any fees for cancelling the refund?", "确认"),
        ("Refund order ORD1001 because damaged", "does the refund cost anything?", "confirm"),
        ("退款 ORD1001，原因是损坏", "is it hard to cancel the refund?", "确认"),
        ("退款 ORD1001，原因是损坏", "is there a cancellation fee?", "确认"),
        ("退款 ORD1001，原因是损坏", "what happens if I cancel the refund?", "确认"),
        ("退款 ORD1001，原因是损坏", "how much do I get back if I cancel the refund?", "确认"),
    ],
)
async def test_a_question_about_the_task_keeps_the_waiting_write_parked(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The question is answered as asked, and the write waits behind it. It is
    # not armed: the word after the question stages it again and asks.
    assert not calls and not result.get("pending_confirmation")
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert len(result.get("state_stack") or []) == 1
    after = await invoke(graph, word)
    assert not calls and after.get("pending_confirmation")


@pytest.mark.parametrize(
    ("waiting", "turn", "slot"),
    [
        ("退款 ORD1001", "取消退款要收费吗", "reason"),
        ("我想要退款", "取消退款流程是什么", "order_id"),
        ("退货 ORD1001", "取消退货要收费吗", "reason"),
        ("退款", "取消退款要收费吗", "order_id"),
        # An acknowledgement opens the turn: the words are still no answer.
        ("退款 ORD1001", "好的，取消退款要收费吗", "reason"),
        ("我想要退款", "是的，退款流程是什么", "order_id"),
        ("退款 ORD1001", "yes, is there a cancellation fee?", "reason"),
        ("退款 ORD1001", "well, is there a cancellation fee?", "reason"),
    ],
)
async def test_a_question_about_the_task_answers_no_slot_prompt(
    waiting: str, turn: str, slot: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, waiting)
    result = await invoke(graph, turn)
    # The question is answered; the words are no answer of the prompt.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    # The task waits behind the answer; the word after it resumes the prompt.
    after = await invoke(graph, "确认")
    assert not calls and not after.get("pending_confirmation")
    assert slot in (after.get("pending_slots") or [])


@pytest.mark.parametrize(
    "turn",
    [
        "取消退款要收费吗",
        "退款要收费吗",
        "is there a cancellation fee?",
        "are there any fees for the refund?",
        # Politeness or a filler opens the question: the words are no answer
        # of the check, and the question opens nothing.
        "please, is there a cancellation fee?",
        "thanks, is there a cancellation fee?",
        "go ahead, is there a cancellation fee?",
        "well, is there a cancellation fee?",
    ],
)
async def test_a_question_about_the_task_opens_no_task_beside_the_proposed_check(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "如果物品损坏，退款 ORD1001，原因是缺陷")
    result = await invoke(graph, turn)
    # The question is answered. It opens no task and cancels nothing, as the
    # how-to question does beside a proposed check.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_slots")
    assert not result.get("pending_confirmation")
    assert not result.get("state_stack")


@pytest.mark.parametrize(
    ("staging", "turn"),
    [
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "yes; is there a cancellation fee?"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "yes, is there a cancellation fee?"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "yes. is there a cancellation fee?"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "yes; what is your return policy?"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "yes; does the refund cost anything?"),
        ("If damaged, refund order ORD1001 because defective", "yes; is there a cancellation fee?"),
        # The word that the rule leg does not read in the whole turn: it read
        # the thing the question names, and the "取消" of the question as the
        # command, so the check stayed proposed.
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "好的，取消退款要收费吗"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "是的，取消退款要收费吗"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "确认，取消退款要收费吗"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "可以的，取消退款要收费吗"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "好的，退款流程是什么"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "嗯，退款要手续费吗"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "yes; 取消退款要收费吗"),
        (
            "If damaged, refund order ORD1001 because defective",
            "okay, is there a cancellation fee?",
        ),
        (
            "If damaged, refund order ORD1001 because defective",
            "yeah, does the refund cost anything?",
        ),
    ],
)
async def test_an_acknowledged_question_about_the_task_lets_the_proposed_check_go_ahead(
    staging: str, turn: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The word lets the check go ahead, as beside a question about the past;
    # the question is answered after it. No task is opened and nothing is
    # cancelled.
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert "FAQ answer:" in result["response"]
    # The question is asked for without the words that open the turn.
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_admission_request")


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        ("退款成功了吗", "好的，退款流程是什么", "ORD1001"),
        ("退款成功了吗", "是的，取消退款要收费吗", "ORD1001"),
        ("has the refund been issued?", "okay, is there a cancellation fee?", "ORD1001"),
        # The word the rule leg reads: the contract of the turn before.
        ("has the refund been issued?", "yes; is there a cancellation fee?", "ORD1001"),
    ],
)
async def test_the_word_before_a_policy_question_lets_a_check_of_the_past_go_ahead(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The word lets the check of the past go ahead; the order is still asked
    # for. The question waits in the queue and is answered with the check.
    assert result["intent"] == "query_order"
    assert not calls and result.get("pending_slots") == ["order_id"]
    assert not result.get("pending_admission_request")
    after = await invoke(graph, word)
    # The turn of the id answers the question that waited in the queue.
    assert not after.get("pending_slots")
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    assert "FAQ answer:" in after["response"]


@pytest.mark.parametrize(
    "turn",
    [
        "退款流程是什么",
        "退款流程",
        "退款要手续费吗",
        "退款有手续费吗",
        "取消退款要收费吗",
        "退货流程是什么",
        # The cancel word of the question: the turn cancelled nothing.
        "取消订单要收费吗",
        "取消订单收费吗",
        "取消订单有手续费吗",
        # An acknowledgement opens the question.
        "好的，退款流程是什么",
        "好的，取消退款要收费吗",
        "是的，取消退款要收费吗",
        # Politeness opens the question.
        "please, does the refund cost anything?",
        "thanks, is there a cancellation fee?",
        # In English.
        "does the refund cost anything?",
        "is there a cancellation fee?",
        "okay, is there a cancellation fee?",
        "yes; is there a cancellation fee?",
        "yeah, does the refund cost anything?",
        # The how-to question was answered as asked before.
        "怎么退款",
        "how do I get a refund?",
    ],
)
async def test_a_question_about_the_policy_of_a_task_opens_no_task_with_nothing_waiting(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The question is answered as asked. With nothing waiting it opened the
    # task the question names, or cancelled: the rule that answers it beside
    # a waiting write did not reach the first turn.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_slots")
    assert not result.get("pending_confirmation")
    assert not result.get("pending_admission_request")


@pytest.mark.parametrize(
    "turn",
    [
        # A word of asking opens the question.
        "请问，退款流程是什么",
        "请问一下，退款要手续费吗",
        "请问，取消订单要收费吗",
        "问一下，退款要手续费吗",
        "想问一下，退款流程是什么",
        "我想问一下，退款流程是什么",
        "麻烦问一下，退款要手续费吗",
        # An apology opens it.
        "不好意思，退款流程是什么",
        "打扰一下，退款要手续费吗",
        # A filler opens it.
        "对了，退款要手续费吗",
        # In English.
        "excuse me, is there a cancellation fee?",
        "may I ask, does the refund cost anything?",
        "can I ask, is there a cancellation fee?",
        "I'd like to ask, is there a cancellation fee?",
        "I was wondering, does the refund cost anything?",
        "quick question: does the refund cost anything?",
    ],
)
async def test_a_question_led_by_a_word_of_asking_opens_no_task_with_nothing_waiting(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The word introduces the question and carries nothing. Read alone, it
    # hid the question from the grammar: the turn opened the task the
    # question names, or cancelled.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_slots")
    assert not result.get("pending_confirmation")
    assert not result.get("pending_admission_request")


@pytest.mark.parametrize(
    "turn",
    [
        # The how-to question after the word was answered as asked before.
        "请问，怎么退款",
        "不好意思，怎么取消退款",
        "excuse me, how do I cancel the refund?",
    ],
)
async def test_a_how_to_question_after_a_word_of_asking_is_answered_as_asked(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The how-to question opens no task, with or without its word. The query
    # of the knowledge lane is not what this test guards.
    assert not calls
    assert "FAQ answer:" in result["response"]
    assert faq.match.await_count == 1
    assert not result.get("pending_slots")
    assert not result.get("pending_confirmation")
    assert not result.get("pending_admission_request")


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        ("退款 ORD1001，原因是损坏", "请问，退款流程是什么", "确认"),
        ("退款 ORD1001，原因是损坏", "请问，取消退款要收费吗", "确认"),
        ("退款 ORD1001，原因是损坏", "不好意思，取消退款有手续费吗", "确认"),
        (
            "Refund order ORD1001 because damaged",
            "excuse me, is there a cancellation fee?",
            "confirm",
        ),
        (
            "Refund order ORD1001 because damaged",
            "may I ask, does the refund cost anything?",
            "confirm",
        ),
    ],
)
async def test_a_question_led_by_a_word_of_asking_keeps_the_waiting_write_parked(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The question is answered as asked and the write waits behind it. Read
    # without its word, "excuse me, is there a cancellation fee?" was the
    # cancel command and withdrew the write.
    assert not calls and not result.get("pending_confirmation")
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert len(result.get("state_stack") or []) == 1
    after = await invoke(graph, word)
    assert not calls and after.get("pending_confirmation")


@pytest.mark.parametrize(
    ("waiting", "turn", "slot"),
    [
        ("退款 ORD1001", "请问，取消退款要收费吗", "reason"),
        ("我想要退款", "excuse me, does the refund cost anything?", "order_id"),
    ],
)
async def test_a_question_led_by_a_word_of_asking_answers_no_slot_prompt(
    waiting: str, turn: str, slot: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, waiting)
    result = await invoke(graph, turn)
    # The question is answered; the words are no answer of the prompt.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    # The task waits behind the answer; the word after it resumes the prompt.
    after = await invoke(graph, "确认")
    assert not calls and not after.get("pending_confirmation")
    assert slot in (after.get("pending_slots") or [])


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "请问，取消退款要收费吗", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "不好意思，取消退款有手续费吗", "确认"),
        (
            "If damaged, refund order ORD1001 because defective",
            "excuse me, is there a cancellation fee?",
            "confirm",
        ),
    ],
)
async def test_a_question_led_by_a_word_of_asking_keeps_the_proposed_check(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The question is answered and the check stays proposed for the word, as
    # behind the question without its word.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_slots") and not result.get("pending_confirmation")
    proposal = result.get("pending_admission_request") or {}
    asked = first.get("pending_admission_request") or {}
    assert proposal.get("query") == asked.get("query")
    assert proposal.get("verdict") == asked.get("verdict")
    after = await invoke(graph, word)
    assert after["intent"] == "query_order"
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    assert not after.get("pending_admission_request")


@pytest.mark.parametrize(
    ("turn", "reason", "confirm", "intent"),
    [
        ("请问，退款 ORD1001，原因是损坏", "损坏", "确认", "refund"),
        ("不好意思，我想退货 ORD1001，原因是尺寸不合适", "尺寸不合适", "确认", "return"),
        ("excuse me, refund order ORD1001 because damaged", "damaged", "confirm", "refund"),
    ],
)
async def test_a_request_after_a_word_of_asking_is_staged(
    turn: str, reason: str, confirm: str, intent: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The word introduces a request here: the request is staged and asked as
    # without the word. No question is answered.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    assert faq.match.await_count == 0
    await invoke(graph, confirm)
    assert [(name, args["order_id"]) for name, args in calls] == [(intent, "ORD1001")]


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        # A question that is not about the task.
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "what is your return policy?", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "你们的退货政策是什么", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "怎么退货", "确认"),
        # The rule leg takes the word of asking off the how-to question, and
        # the question is then a span of its own in the turn: the check stays
        # proposed behind it.
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "请问，怎么退货", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "请问一下，怎么退货", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "怎么取消订单", "确认"),
        (
            "If damaged, refund order ORD1001 because defective",
            "what is your return policy?",
            "yes",
        ),
        (
            "If damaged, refund order ORD1001 because defective",
            "how do I return an item?",
            "yes",
        ),
        (
            "If damaged, refund order ORD1001 because defective",
            "what is your privacy policy?",
            "yes",
        ),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "退款要多久", "确认"),
        # A question about the policy of the task.
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "取消退款要收费吗", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "退款流程是什么", "确认"),
        (
            "If damaged, refund order ORD1001 because defective",
            "is there a cancellation fee?",
            "confirm",
        ),
        (
            "If damaged, refund order ORD1001 because defective",
            "well, is there a cancellation fee?",
            "confirm",
        ),
        # Politeness before the question: no word opens it.
        (
            "If damaged, refund order ORD1001 because defective",
            "go ahead, is there a cancellation fee?",
            "confirm",
        ),
    ],
)
async def test_a_question_beside_the_proposed_check_keeps_the_check_proposed(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The question is answered. It is no answer of the proposed check and
    # cancels nothing: the check waits behind it for the word, as a write that
    # is staged waits behind the question. Dropped, the conditional request
    # was forgotten and the word after the answer confirmed nothing.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY.get(turn, turn))
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_slots") and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    proposal = result.get("pending_admission_request") or {}
    asked = first.get("pending_admission_request") or {}
    assert proposal.get("query") == asked.get("query")
    assert proposal.get("verdict") == asked.get("verdict")
    after = await invoke(graph, word)
    assert after["intent"] == "query_order"
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    assert not after.get("pending_admission_request")


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        # Chatter. Thanks alone is a word without an answer: the question is
        # put again to it (test_a_turn_that_answers_neither_way_keeps_…).
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "明白了", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "知道了", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "明白了，谢谢", "确认"),
        ("If damaged, refund order ORD1001 because defective", "got it", "yes"),
        ("If damaged, refund order ORD1001 because defective", "I see", "yes"),
        # A hold phrase.
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "我再想想", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "让我想想", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "我考虑一下", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "等一下", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "稍等", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "稍等一下", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "等等", "确认"),
        ("If damaged, refund order ORD1001 because defective", "let me think", "yes"),
        ("If damaged, refund order ORD1001 because defective", "wait", "yes"),
        ("If damaged, refund order ORD1001 because defective", "hold on", "yes"),
        ("If damaged, refund order ORD1001 because defective", "give me a moment", "yes"),
        ("If damaged, refund order ORD1001 because defective", "one moment", "yes"),
        ("If damaged, refund order ORD1001 because defective", "let me check first", "yes"),
        # A question the rules do not know.
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "你们几点上班", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "你们在哪", "确认"),
        ("如果物品损坏，退款 ORD1001，原因是缺陷", "你们支持货到付款吗", "确认"),
        ("If damaged, refund order ORD1001 because defective", "do you ship to Australia?", "yes"),
        ("If damaged, refund order ORD1001 because defective", "where are you located?", "yes"),
        ("If damaged, refund order ORD1001 because defective", "what time do you open?", "yes"),
        (
            "If damaged, refund order ORD1001 because defective",
            "do you have a phone number?",
            "yes",
        ),
    ],
)
async def test_a_turn_that_opens_no_task_keeps_the_proposed_check(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The turn is answered and opens no task. It is no answer of the proposed
    # check and cancels nothing: the check waits behind it for the word, as a
    # write that is staged waits behind the same turn. Dropped, the
    # conditional request was forgotten and the word after the turn confirmed
    # nothing.
    assert not calls
    assert result["intent"] == "unknown"
    assert result["response"] and not _cancelled_reply(result["response"])
    assert not result.get("pending_slots") and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    proposal = result.get("pending_admission_request") or {}
    asked = first.get("pending_admission_request") or {}
    assert proposal.get("query") == asked.get("query")
    assert proposal.get("verdict") == asked.get("verdict")
    assert proposal.get("staged_at") == asked.get("staged_at")
    after = await invoke(graph, word)
    assert after["intent"] == "query_order"
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    assert not after.get("pending_admission_request")


@pytest.mark.parametrize(
    ("staging", "turn", "word"),
    [
        ("退款成功了吗", "谢谢", "确认"),
        ("退款成功了吗", "我再想想", "确认"),
        ("退款成功了吗", "你们几点上班", "确认"),
        ("has the refund been issued?", "thanks", "yes"),
        ("has the refund been issued?", "do you ship to Australia?", "yes"),
    ],
)
async def test_a_turn_that_opens_no_task_keeps_a_proposed_check_of_the_past(
    staging: str, turn: str, word: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The proposal about the past waits the same way behind the turn.
    assert not calls and result["intent"] == "unknown"
    proposal = result.get("pending_admission_request") or {}
    asked = first.get("pending_admission_request") or {}
    assert proposal.get("query") == asked.get("query")
    assert proposal.get("verdict") == asked.get("verdict") == "clarify_history"
    after = await invoke(graph, word)
    # The word lets the check go ahead, and the order is still open.
    assert after["intent"] == "query_order"
    assert not calls and after.get("pending_slots") == ["order_id"]
    assert not after.get("pending_admission_request")
    done = await invoke(graph, "ORD1001")
    assert done["intent"] == "query_order" and not done.get("pending_slots")
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]


@pytest.mark.parametrize(
    ("turn", "decline", "word"),
    [
        ("谢谢", "不用了", "确认"),
        ("我再想想", "取消", "确认"),
        ("let me think", "no", "yes"),
        ("what is your return policy?", "不用了", "确认"),
        ("do you ship to Australia?", "never mind", "yes"),
    ],
)
async def test_a_decline_ends_a_proposed_check_that_waited_behind_a_turn(
    turn: str, decline: str, word: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "如果物品损坏，退款 ORD1001，原因是缺陷")
    kept = await invoke(graph, turn)
    assert kept.get("pending_admission_request")
    result = await invoke(graph, decline)
    # The decline ends the check that waited, and the word after it confirms
    # nothing.
    assert not calls
    assert result["intent"] in {"cancel", "deny"}
    assert _cancelled_reply(result["response"]) or _denied_reply(result["response"])
    assert not result.get("pending_admission_request")
    after = await invoke(graph, word)
    assert not calls and not after.get("pending_admission_request")


@pytest.mark.parametrize(
    ("first_turn", "second_turn", "word"),
    [
        ("谢谢", "我再想想", "确认"),
        ("what is your return policy?", "谢谢", "确认"),
        ("do you ship to Australia?", "let me think", "yes"),
    ],
)
async def test_two_turns_that_open_no_task_keep_the_proposed_check(
    first_turn: str, second_turn: str, word: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "如果物品损坏，退款 ORD1001，原因是缺陷")
    await invoke(graph, first_turn)
    result = await invoke(graph, second_turn)
    # Each turn leaves the check waiting.
    assert not calls
    assert (result.get("pending_admission_request") or {}).get("verdict") == "clarify_condition"
    after = await invoke(graph, word)
    assert after["intent"] == "query_order"
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    assert not after.get("pending_admission_request")


@pytest.mark.parametrize("turn", ["能不能不取消", "可不可以不取消", "是不是不取消"])
async def test_a_question_form_that_says_not_to_cancel_keeps_the_waiting_write(
    turn: str,
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    assert not calls
    assert not _cancelled_reply(result["response"])
    # The write is neither run nor cancelled: it waits, staged or parked.
    assert result.get("pending_confirmation") or result.get("state_stack")
    again = await invoke(graph, "确认")
    assert not calls
    assert again["pending_confirmation"]["args"]["order_id"] == "ORD1001"


@pytest.mark.parametrize(
    ("first", "turn"),
    [
        ("退款 ORD1001", "不用了"),
        ("退款 ORD1001", "不用了，谢谢"),
        ("退货 ORD1001", "不退了"),
        ("退货 ORD1001", "不了"),
        # The order number is asked: the words are no number and no reason.
        ("因为太重了我想换货", "不需要了"),
        ("因为太重了我想换货", "不要了"),
        ("I want a refund", "no longer need it"),
        # Behind a refusal the words are no number either.
        ("I want a refund", "不，不要了"),
        ("因为太重了我想换货", "no, no longer need it"),
        # Behind a subject or an intensifier the declines stay declines.
        ("退货 ORD1001", "我不退了"),
        ("退货 ORD1001", "我不要退货了"),
        ("退货 ORD1001", "我不用了"),
        ("退货 ORD1001", "真的不用了"),
        ("退货 ORD1001", "真的不退了"),
        ("退款", "我不用了"),
        ("退款", "我不要了"),
        ("退款", "真的不要了"),
        # English declines outside the first list.
        ("I want a refund", "nevermind"),
        ("I want a refund", "stop"),
        ("I want a refund", "no longer"),
        ("I want a refund", "don't bother"),
        ("Refund order ORD1001", "nevermind"),
        ("Refund order ORD1001", "stop"),
        ("Refund order ORD1001", "don't bother"),
    ],
)
async def test_decline_answer_to_a_slot_prompt_cancels_the_task(first: str, turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The slot prompt took the words as the refund reason.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    # The English row gets the English reply.
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    ("first", "turn", "reason", "confirm", "intent"),
    [
        ("退货 ORD1001", "不要了", "不要了", "确认", "return"),
        ("退款 ORD1001", "不需要了", "不需要了", "确认", "refund"),
        ("退货 ORD1001", "不想要了", "不想要了", "确认", "return"),
        # Politeness stands apart from the stored reason.
        ("退货 ORD1001", "不需要了，谢谢", "不需要了", "确认", "return"),
        ("因为 ORD1002 发错货了，另外退货 ORD1001", "不需要了", "不需要了", "确认", "return"),
        ("Refund order ORD1001", "no longer need it", "no longer need it", "confirm", "refund"),
        (
            "Return order ORD1001",
            "I don't need it anymore",
            "I don't need it anymore",
            "confirm",
            "return",
        ),
        # A subject or an intensifier before the words changes nothing.
        ("退货 ORD1001", "我不需要了", "我不需要了", "确认", "return"),
        ("退货 ORD1001", "我不要了", "我不要了", "确认", "return"),
        ("退货 ORD1001", "我真的不需要了", "我真的不需要了", "确认", "return"),
        ("退货 ORD1001", "那我不要了", "那我不要了", "确认", "return"),
        ("退货 ORD1001", "真的不要了", "真的不要了", "确认", "return"),
        ("Refund order ORD1001", "no longer", "no longer", "confirm", "refund"),
        (
            "Refund order ORD1001",
            "we don't need it anymore",
            "we don't need it anymore",
            "confirm",
            "refund",
        ),
        ("退货 ORD1001", "我先不需要了", "我先不需要了", "确认", "return"),
        ("退货 ORD1001", "那么我不需要了", "那么我不需要了", "确认", "return"),
        # A refusal before the words changes nothing, in either language. It
        # is no part of the stored reason, and at a sentence stop it had
        # ended the reason that followed it.
        ("Refund order ORD1001", "no, no longer need it", "no longer need it", "confirm", "refund"),
        (
            "退款 ORD1001",
            "nope, I don't want it anymore",
            "I don't want it anymore",
            "确认",
            "refund",
        ),
        (
            "Return order ORD1001",
            "No. I don't want it anymore",
            "I don't want it anymore",
            "confirm",
            "return",
        ),
        ("退货 ORD1001", "不，不要了", "不要了", "确认", "return"),
        ("退款 ORD1001", "不是，不需要了", "不需要了", "确认", "refund"),
        ("Refund order ORD1001", "no, 不要了", "不要了", "confirm", "refund"),
    ],
)
async def test_words_that_are_a_reason_of_the_item_answer_the_reason_prompt(
    first: str, turn: str, reason: str, confirm: str, intent: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # Read as the decline of the task, the words cancelled it, though they
    # are a reason of the item when they stand beside the request.
    assert not calls
    assert "已取消" not in result["response"] and "cancelled" not in result["response"]
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    assert result["pending_confirmation"]["intent"] == intent
    # The write still waits for its confirmation.
    await invoke(graph, confirm)
    assert [(name, args["order_id"], args["reason"]) for name, args in calls] == [
        (intent, "ORD1001", reason)
    ]


@pytest.mark.parametrize("turn", ["好的，不取消了", "不要取消", "不用取消"])
async def test_words_that_keep_the_write_are_not_a_decline(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    assert not calls
    assert "已取消" not in result["response"]
    # The write is neither run nor cancelled: it waits, staged or parked.
    assert result.get("pending_confirmation") or result.get("state_stack")


@pytest.mark.parametrize(
    "turn",
    [
        "我没说要取消",
        "没说要取消",
        "不是要取消",
        "我没有取消",
        "取消不了",
        "don't cancel it",
        "It is not the refund I want to cancel",
        # "never cancel it" is made of the English decline words and says
        # that nothing is to be cancelled: read as a decline, it withdrew the
        # write the customer meant to keep.
        "never cancel it",
        "never cancel",
        "no, never cancel it",
        "yes, never cancel it",
    ],
)
async def test_a_cancel_the_turn_denies_cancels_nothing(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # The cancel word alone ran the command and discarded the write.
    assert not calls
    assert not _cancelled_reply(result["response"])
    # The write is neither run nor cancelled: it waits, staged or parked.
    assert result.get("pending_confirmation") or result.get("state_stack")
    # It is still there to be confirmed.
    again = await invoke(graph, "确认")
    assert not calls
    assert again["pending_confirmation"]["args"]["order_id"] == "ORD1001"


@pytest.mark.parametrize(
    ("waiting", "turn", "expected"),
    [
        # A staged write.
        (
            "退款 ORD1001，原因是损坏",
            "It is not the refund I want to cancel, track order ORD1001",
            [("track_shipping", "ORD1001")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "没说要取消，查一下 ORD1001 到哪了",
            [("track_shipping", "ORD1001")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "我不是要取消退款，帮我查一下 ORD1001 到哪了",
            [("track_shipping", "ORD1001")],
        ),
        (
            "退款 ORD1001，原因是损坏",
            "never mind, do not cancel it, just track order ORD1001",
            [("track_shipping", "ORD1001")],
        ),
        # Nothing waits yet.
        (
            "",
            "It is not the refund I want to cancel, track order ORD1001",
            [("track_shipping", "ORD1001")],
        ),
    ],
)
async def test_a_lookup_beside_the_denied_cancel_is_served(
    waiting: str, turn: str, expected: list[tuple[str, str]]
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    if waiting:
        await invoke(graph, waiting)
    result = await invoke(graph, turn)
    assert not _cancelled_reply(result["response"])
    assert [(i, a["order_id"]) for i, a in calls] == expected


@pytest.mark.parametrize(
    ("waiting", "turn", "expected"),
    [
        # The new write takes the place of the waiting one, which is parked.
        (
            "退款 ORD1001，原因是损坏",
            "It is not the refund I want to cancel, refund order ORD1002 because damaged",
            {"order_id": "ORD1002", "reason": "damaged"},
        ),
        # The reason asked for is on the turn.
        ("退款 ORD1001", "我没说要取消，原因是损坏", {"order_id": "ORD1001", "reason": "损坏"}),
    ],
)
async def test_a_write_beside_the_denied_cancel_is_staged(
    waiting: str, turn: str, expected: dict[str, str]
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, waiting)
    result = await invoke(graph, turn)
    assert not calls
    assert not _cancelled_reply(result["response"])
    assert result["pending_confirmation"]["args"] == expected


@pytest.mark.parametrize(
    ("waiting", "turn"),
    [
        ("退款 ORD1001", "我没说要取消"),
        ("退款 ORD1001", "don't cancel"),
        ("退款 ORD1001", "I did not cancel it"),
        ("查订单", "我没说要取消"),
        # A refusal that introduces the clause: the clause was taken off, and
        # the refusal was filed as the reason of a staged refund.
        ("Refund order ORD1001", "no, don't cancel"),
        ("Refund order ORD1001", "no, do not cancel"),
        ("Refund order ORD1001", "no, don't cancel it"),
        ("Refund order ORD1001", "no, never cancel it"),
        ("Refund order ORD1001", "never cancel it"),
        ("退款 ORD1001", "never cancel"),
        ("退货 ORD1001", "不，别取消"),
    ],
)
async def test_a_denied_cancel_answers_no_slot_question(waiting: str, turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, waiting)
    result = await invoke(graph, turn)
    assert not calls
    assert not _cancelled_reply(result["response"])
    # The open question is put again: no slot took the words.
    assert result.get("pending_slots") == first.get("pending_slots")
    assert not result.get("pending_confirmation")


@pytest.mark.parametrize(
    "turn", ["cancel the order, not the refund", "Don't refund, cancel it", "not sure, cancel it"]
)
async def test_a_cancel_that_is_not_denied_still_cancels(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    assert not calls
    assert _cancelled_reply(result["response"])
    assert not result.get("pending_confirmation") and not result.get("state_stack")


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


@pytest.mark.parametrize(
    ("staging", "turn", "expected"),
    [
        ("Refund order ORD1001 because damaged", "cancel", "has been cancelled"),
        ("Refund order ORD1001 because damaged", "never mind", "has been cancelled"),
        ("Refund order ORD1001 because damaged", "no", "nothing was changed"),
        ("Refund order", "never mind", "has been cancelled"),
    ],
)
async def test_cancel_and_deny_replies_answer_an_english_ask_in_english(
    staging: str, turn: str, expected: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, staging)
    result = await invoke(graph, turn)
    # The question was English; the answer was Chinese.
    assert not calls
    assert expected in result["response"]
    assert not _has_cjk(result["response"])


@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        (
            ["Refund order ORD1001 because damaged", "what is your return policy?", "cancel"],
            "Back to the previous task",
        ),
        (["what is your return policy?", "yes"], "confirmed"),
        (["what is your return policy?", "no"], "Okay, cancelled."),
    ],
)
async def test_other_control_replies_answer_in_english(turns: list[str], expected: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result: dict[str, Any] = {}
    for turn in turns:
        result = await invoke(graph, turn)
    assert not calls
    assert expected in result["response"]
    assert not _has_cjk(result["response"])


def _asks_reason(prompt: str) -> bool:
    return "原因" in prompt or "reason" in prompt.lower()


def _asks_order(prompt: str) -> bool:
    return "订单号" in prompt or "order number" in prompt.lower()


@pytest.mark.parametrize(
    ("first", "turn"),
    [
        ("退款 ORD1001", "yes"),
        ("退款 ORD1001", "好的"),
        ("退款 ORD1001", "确认"),
        ("退款 ORD1001", "ok"),
        ("退款 ORD1001", "sure"),
        ("退款 ORD1001", "嗯嗯"),
        ("退款 ORD1001", "好的谢谢"),
        ("退货 ORD1001", "好的好的"),
    ],
)
async def test_acknowledgement_answer_to_a_slot_prompt_fills_no_slot(first: str, turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The word became the reason of the refund; a second word ran the refund.
    assert not calls and not result.get("pending_confirmation")
    assert result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"]
    assert _asks_reason(result["slot_prompt"])
    again = await invoke(graph, turn)
    assert not calls and again["pending_slots"] == ["reason"]
    staged = await invoke(graph, "尺寸不合适")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "尺寸不合适"}
    assert not calls


@pytest.mark.parametrize(
    ("first", "turn", "reason"),
    [
        ("退款 ORD1001", "不是", "尺寸不合适"),
        ("退款 ORD1001", "不知道", "尺寸不合适"),
        ("退款 ORD1001", "随便", "尺寸不合适"),
        ("退款 ORD1001", "没有", "尺寸不合适"),
        ("退款 ORD1001", "不", "尺寸不合适"),
        ("退货 ORD1001", "不知道。", "尺寸不合适"),
        ("退款 ORD1001", "谢谢，不知道", "尺寸不合适"),
        ("Refund order ORD1001", "no", "damaged"),
        ("Refund order ORD1001", "nope", "damaged"),
        ("Refund order ORD1001", "don't know", "damaged"),
        ("Refund order ORD1001", "I don't know", "damaged"),
        ("Refund order ORD1001", "no reason", "damaged"),
        ("Refund order ORD1001", "whatever", "damaged"),
        ("Refund order ORD1001", "no.", "damaged"),
        # A refusal before an acknowledgement word or one that asks to go on
        # states no more than the refusal, in Chinese as in English.
        ("退款 ORD1001", "不，好的", "尺寸不合适"),
        ("退款 ORD1001", "不是，好的", "尺寸不合适"),
        ("退款 ORD1001", "不，继续", "尺寸不合适"),
        ("Refund order ORD1001", "no, ok", "damaged"),
        ("Refund order ORD1001", "nope, sure", "damaged"),
    ],
)
async def test_refusal_or_non_answer_to_a_slot_prompt_fills_no_slot(
    first: str, turn: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The word became the reason of a staged refund.
    assert not calls and not result.get("pending_confirmation")
    assert result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"]
    assert _asks_reason(result["slot_prompt"])
    staged = await invoke(graph, reason)
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    assert not calls


@pytest.mark.parametrize(
    ("first", "turn", "again"),
    [
        # The words that ask to go on, at the reason prompt.
        ("Refund order ORD1001", "continue", "confirm"),
        ("Refund order ORD1001", "Continue.", "confirm"),
        ("Refund order ORD1001", "go on", "confirm"),
        ("Refund order ORD1001", "carry on", "confirm"),
        ("Refund order ORD1001", "keep going", "confirm"),
        ("Refund order ORD1001", "move on", "confirm"),
        ("Refund order ORD1001", "resume", "confirm"),
        ("Refund order ORD1001", "please continue", "confirm"),
        ("Refund order ORD1001", "continue please", "confirm"),
        ("Refund order ORD1001", "proceed", "confirm"),
        ("Refund order ORD1001", "go ahead", "confirm"),
        ("Refund order ORD1001", "on with it", "confirm"),
        ("Refund order ORD1001", "get on with it", "confirm"),
        ("Refund order ORD1001", "next", "confirm"),
        ("Refund order ORD1001", "please begin", "confirm"),
        ("Refund order ORD1001", "please start", "confirm"),
        # Politeness alone.
        ("Refund order ORD1001", "please", "confirm"),
        ("Refund order ORD1001", "do it", "confirm"),
        ("Refund order ORD1001", "thank you", "confirm"),
        # With an acknowledgement or a refusal before them.
        ("Refund order ORD1001", "yes, continue", "confirm"),
        ("Refund order ORD1001", "ok, go on", "confirm"),
        ("Refund order ORD1001", "no, continue", "confirm"),
        ("Refund order ORD1001", "no. go on", "confirm"),
        ("Refund order ORD1001", "no, please", "confirm"),
        ("Refund order ORD1001", "no, ok", "confirm"),
        # The reason prompt of a return, and the Chinese words.
        ("Return order ORD1001", "continue", "confirm"),
        ("Return order ORD1001", "please proceed", "confirm"),
        ("退货 ORD1001", "麻烦了", "确认"),
        ("退款 ORD1001", "谢谢", "确认"),
        ("退款 ORD1001", "谢谢你", "确认"),
    ],
)
async def test_politeness_and_go_on_words_fill_no_slot(first: str, turn: str, again: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The words became the reason of a staged write, and one "confirm" ran it.
    assert not calls and not result.get("pending_confirmation")
    assert result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"]
    assert _asks_reason(result["slot_prompt"])
    # Nothing is staged since, so the word that confirms runs nothing.
    confirmed = await invoke(graph, again)
    assert not calls and not confirmed.get("pending_confirmation")
    assert confirmed["pending_slots"] == ["reason"]
    assert _asks_reason(confirmed["slot_prompt"])


@pytest.mark.parametrize(
    "turn",
    ["continue", "go on", "carry on", "please continue", "proceed", "go ahead", "please", "do it"],
)
async def test_go_on_words_do_not_run_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    staged = await invoke(graph, "Refund order ORD1001 because damaged")
    result = await invoke(graph, turn)
    # Only an acknowledgement runs a waiting write. These words park it, as
    # every turn that states no request does, and it is still there to confirm.
    assert not calls and not result.get("pending_confirmation")
    parked = _parked(result, "refund")
    assert len(parked) == 1
    assert parked[0]["filled_slots"] == {"order_id": "ORD1001", "reason": "damaged"}
    assert 'Reply "confirm" to continue it' in result["response"]
    rearmed = await invoke(graph, "confirm")
    assert not calls
    assert rearmed["pending_confirmation"]["args"] == staged["pending_confirmation"]["args"]
    await invoke(graph, "confirm")
    assert [(intent, args["order_id"]) for intent, args in calls] == [("refund", "ORD1001")]


@pytest.mark.parametrize("turn", ["continue", "please", "go on"])
async def test_go_on_words_fill_no_order_either(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "I want a refund")
    result = await invoke(graph, turn)
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("filled_slots")
    assert _asks_order(result["slot_prompt"])


@pytest.mark.parametrize(
    ("first", "turn", "reason"),
    [
        ("退款 ORD1001", "不好吃", "不好吃"),
        ("退款 ORD1001", "不喜欢", "不喜欢"),
        ("退款 ORD1001", "没有用", "没有用"),
        ("退款 ORD1001", "味道不对", "味道不对"),
        ("退款 ORD1001", "没有收到货", "没有收到货"),
        ("Refund order ORD1001", "changed my mind", "changed my mind"),
        ("Refund order ORD1001", "too small", "too small"),
        ("Refund order ORD1001", "I don't want it", "I don't want it"),
    ],
)
async def test_terse_reasons_are_still_reasons(first: str, turn: str, reason: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # Only a bare refusal or non-answer states no reason; a terse one does.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}


@pytest.mark.parametrize(
    ("first", "turn", "reason"),
    [
        ("退款 ORD1001，原因是损坏", "退款 ORD1002，原因是损坏，我不用了", "损坏"),
        ("退货 ORD1001，原因是尺寸不合适", "退货 ORD1002，原因是穿不了，不用了", "穿不了"),
        (
            "Refund order ORD1001 because it broke",
            "Refund order ORD1002 because damaged, never mind",
            "damaged",
        ),
    ],
)
async def test_trailing_decline_clause_is_no_part_of_the_reason(
    first: str, turn: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The request of the turn is staged with the reason alone. What becomes
    # of the write that waited is the reading of a turn that holds a request.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1002", "reason": reason}


@pytest.mark.parametrize(
    ("first", "turn", "reason"),
    [
        ("退货 ORD1001，原因是尺寸不合适", "退货 ORD1002，原因是穿不了，不要了", "穿不了，不要了"),
        ("退款 ORD1001，原因是损坏", "退款 ORD1002，原因是坏了，不想要了", "坏了，不想要了"),
    ],
)
async def test_item_reason_after_the_reason_of_a_request_stays_in_it(
    first: str, turn: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # "不要了" is what the reason prompt takes as its answer. After the reason
    # of a request it is read the same way, not as a decline of what waited.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1002", "reason": reason}


@pytest.mark.parametrize(
    ("first", "turn", "reason"),
    [
        ("退货 ORD1001", "ORD1001", "尺寸不合适"),
        ("退货 ORD1001", "ORD1002", "尺寸不合适"),
        ("退货 ORD1001", "是 ORD1001", "尺寸不合适"),
        ("退货 ORD1001", "它是 ORD1001", "尺寸不合适"),
        ("退款 ORD1001", "ORD1001", "损坏"),
        ("退款 ORD1001", "ORD1002", "损坏"),
        ("Return order ORD1001", "ORD1001", "damaged"),
        ("Refund order ORD1001", "ORD1002", "damaged"),
    ],
)
async def test_order_number_at_a_reason_prompt_is_no_reason(
    first: str, turn: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The number was filed as the reason of a staged write.
    assert not calls and not result.get("pending_confirmation")
    assert result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"]
    assert _asks_reason(result["slot_prompt"])
    staged = await invoke(graph, reason)
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    assert not calls


@pytest.mark.parametrize(
    ("first", "turn", "confirm", "reason", "intent"),
    [
        ("退货 ORD1001", "ORD1001", "确认", "尺寸不合适", "return"),
        ("退货 ORD1001", "ORD1002", "确认", "尺寸不合适", "return"),
        # "订单号 ORD1001" and "order ORD1001" carry a keyword of the read:
        # the order is looked up and the write waits; nothing else changes.
        ("退货 ORD1001", "订单号 ORD1001", "确认", "尺寸不合适", "return"),
        ("Return order ORD1001", "order ORD1001", "confirm", "damaged", "return"),
        ("Refund order ORD1001", "ORD1002", "confirm", "damaged", "refund"),
    ],
)
async def test_confirm_after_an_order_number_at_the_reason_prompt_runs_nothing(
    first: str, turn: str, confirm: str, reason: str, intent: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())

    def writes() -> list[tuple[str, str]]:
        return [(i, a["order_id"]) for i, a in calls if i in {"refund", "return"}]

    await invoke(graph, first)
    await invoke(graph, turn)
    result = await invoke(graph, confirm)
    # The word executed the write with the number as its reason.
    assert not writes() and not result.get("pending_confirmation")
    assert result["pending_slots"] == ["reason"]
    staged = await invoke(graph, reason)
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    await invoke(graph, confirm)
    assert writes() == [(intent, "ORD1001")]


@pytest.mark.parametrize(
    ("first", "turn", "reason"),
    [
        ("退货 ORD1001", "ORD1001 坏了", "ORD1001 坏了"),
        ("退货 ORD1001", "因为 ORD1001 坏了", "ORD1001 坏了"),
        ("退货 ORD1001", "ORD1001，尺寸不合适", "ORD1001，尺寸不合适"),
        ("Refund order ORD1001", "ORD1001 is damaged", "damaged"),
    ],
)
async def test_reason_that_names_the_order_stays_a_reason(
    first: str, turn: str, reason: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # Words beside the order state the reason; the number alone does not.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}


@pytest.mark.parametrize("turn", ["好的好的", "好的谢谢"])
async def test_glued_politeness_acknowledgements_run_the_waiting_write(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # Listed words written as one token: the gate read them as other words and
    # put the question again.
    assert [(i, a["order_id"]) for i, a in calls] == [("refund", "ORD1001")]
    assert not result.get("pending_confirmation")


@pytest.mark.parametrize(
    ("first", "turn", "read"),
    [
        ("退款", "yes", None),
        ("退款", "不知道", None),
        ("查订单", "yes", "query_order"),
        ("查订单", "没有", "query_order"),
        ("查物流", "好的", "track_shipping"),
    ],
)
async def test_words_that_are_no_order_number_fill_no_order_slot(
    first: str, turn: str, read: str | None
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The read ran with the word as its order; the write took it as the order
    # it would act on.
    assert not calls
    assert result["filled_slots"] == {}
    # The write asks for the order first and keeps the reason open behind it.
    assert result["pending_slots"] == (["order_id", "reason"] if read is None else ["order_id"])
    assert _asks_order(result["slot_prompt"])
    answered = await invoke(graph, "ORD1002")
    if read is None:
        assert not calls and answered["pending_slots"] == ["reason"]
    else:
        assert [(i, a["order_id"]) for i, a in calls] == [(read, "ORD1002")]


def _parked(result: dict[str, Any], intent: str) -> list[dict[str, Any]]:
    return [item for item in result["state_stack"] if item.get("intent") == intent]


@pytest.mark.parametrize(
    ("first", "intent", "turn", "read"),
    [
        ("退款", "refund", "track order ORD1002", "track_shipping"),
        ("退款", "refund", "track ORD1002", "track_shipping"),
        ("退货", "return", "track order ORD1002", "track_shipping"),
        ("退款", "refund", "where is order ORD1002", "query_order"),
    ],
)
async def test_read_request_for_another_order_is_no_order_answer(
    first: str, intent: str, turn: str, read: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # One word beside the order passed for an answer: the read was lost and
    # the write waited on the order of the other request.
    assert [(i, a["order_id"]) for i, a in calls] == [(read, "ORD1002")]
    assert not result.get("pending_confirmation")
    parked = _parked(result, intent)
    assert len(parked) == 1 and parked[0].get("filled_slots", {}) == {}


async def test_request_with_one_word_beside_an_order_is_no_bare_order_reference() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款")
    result = await invoke(graph, "complain ORD1002")
    # The rule leg labels the complaint, but one word beside the order read
    # as a bare order reference: detection was skipped and the refund took
    # the order as its own.
    assert not calls and not result.get("pending_confirmation")
    # The complaint is a task of its own and keeps the order it names.
    assert result["intent"] == "complaint"
    assert result["filled_slots"] == {"order_id": "ORD1002"}
    assert result["pending_slots"] == ["category", "description"]
    parked = _parked(result, "refund")
    assert len(parked) == 1 and parked[0].get("filled_slots", {}) == {}


class _CountingRuleDetector(RuleBasedIntentDetector):
    """Rule detector that counts the turns it was asked about."""

    def __init__(self) -> None:
        super().__init__()
        self.turns = 0

    async def detect_multi(
        self, query: str, context: dict[str, Any] | None = None
    ) -> IntentDetection:
        self.turns += 1
        return await super().detect_multi(query, context)


@pytest.mark.parametrize(
    "turn", ["ORD1002", "订单号 ORD1002", "order ORD1002", "my order is ORD1002"]
)
async def test_bare_order_reference_still_fills_the_open_order_slot(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款")
    result = await invoke(graph, turn)
    # Narrowed to references that leave no verb beside the order, the
    # shortcut still covers the bare answer.
    assert not calls and result["filled_slots"] == {"order_id": "ORD1002"}
    assert result["pending_slots"] == ["reason"]


@pytest.mark.parametrize(
    "turn", ["ORD1002", "订单号 ORD1002", "order ORD1002", "my order is ORD1002"]
)
async def test_bare_order_reference_costs_no_detection_round(turn: str) -> None:
    from unittest.mock import Mock

    from app.services.dialogue.nodes import NodeFactory
    from app.services.dialogue.state import DialogueState

    detector = _CountingRuleDetector()
    factory = NodeFactory(
        intent_detector=detector,
        slot_filler=None,
        tool_registry=Mock(),
        llm_service=None,
    )
    state = DialogueState(
        message=turn, intent="refund", filled_slots={}, pending_slots=["order_id", "reason"]
    )

    # The reference alone is the hottest mid-collection turn: request
    # discovery leaves it to the slot prompt.
    assert await factory.prepare_requests_node(state) == {"multi_intent_original_message": turn}
    assert detector.turns == 0


@pytest.mark.parametrize("turn", ["track ORD1002", "complain ORD1002"])
async def test_word_beside_the_order_goes_through_detection(turn: str) -> None:
    from unittest.mock import Mock

    from app.services.dialogue.nodes import NodeFactory
    from app.services.dialogue.state import DialogueState

    detector = _CountingRuleDetector()
    factory = NodeFactory(
        intent_detector=detector,
        slot_filler=None,
        tool_registry=Mock(),
        llm_service=None,
    )
    state = DialogueState(
        message=turn, intent="refund", filled_slots={}, pending_slots=["order_id", "reason"]
    )

    result = await factory.prepare_requests_node(state)

    assert detector.turns == 1
    assert result["request_detection"]["intent"] in {"track_shipping", "complaint"}


@pytest.mark.parametrize(
    "turn", ["退 ORD1002", "it is ORD1002", "我的订单是 ORD1002", "就 ORD1002"]
)
async def test_word_beside_the_order_answer_still_fills_the_open_order_slot(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款")
    result = await invoke(graph, turn)
    assert not calls
    assert result["intent"] == "refund"
    assert result["filled_slots"] == {"order_id": "ORD1002"}
    assert result["pending_slots"] == ["reason"]


_UNLABELLED_LOOKUPS = [
    "查一下 ORD1002",
    "查 ORD1002",
    "查询 ORD1002",
    "check ORD1002",
    "where ORD1002",
    "看一下 ORD1002",
    "看看 ORD1002",
    "请问 ORD1002 在哪",
    "麻烦查一下 ORD1002",
]


@pytest.mark.parametrize("first", ["退款", "退货"])
@pytest.mark.parametrize("turn", _UNLABELLED_LOOKUPS)
async def test_unlabelled_lookup_runs_and_is_no_order_of_a_waiting_write(
    first: str, turn: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # Bound as the order, it aimed the waiting refund or return at the order
    # the customer asked to see. The lookup is the request: it runs, and the
    # write is parked with its order still open.
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1002")]
    assert not result.get("pending_confirmation")
    write = "refund" if first == "退款" else "return"
    parked = _parked(result, write)
    assert len(parked) == 1 and parked[0].get("filled_slots", {}) == {}
    resumed = await invoke(graph, "确认")
    assert resumed["intent"] == write and "order_id" in resumed["pending_slots"]


@pytest.mark.parametrize("first", ["退款", "退货"])
async def test_acknowledged_lookup_is_no_order_of_a_waiting_write(first: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, "好的，查一下 ORD1002")
    # An acknowledgement before the lookup makes it no answer either.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("filled_slots") and not result.get("pending_slots")
    assert result["intent"] == "unknown"
    parked = _parked(result, "refund" if first == "退款" else "return")
    assert len(parked) == 1 and parked[0].get("filled_slots", {}) == {}


@pytest.mark.parametrize(
    ("turn", "orders"),
    [
        ("查一下 ORD1001", ["ORD1001"]),
        ("查 ORD1001", ["ORD1001"]),
        ("查询 ORD1001", ["ORD1001"]),
        ("看一下 ORD1001", ["ORD1001"]),
        ("看看 ORD1001", ["ORD1001"]),
        ("请问 ORD1001 在哪", ["ORD1001"]),
        ("麻烦查一下 ORD1001", ["ORD1001"]),
        ("check ORD1001", ["ORD1001"]),
        ("where ORD1001", ["ORD1001"]),
        ("我昨天买了东西，查一下 ORD1001", ["ORD1001"]),
        ("查一下 ORD1001 和 ORD1002", ["ORD1001", "ORD1002"]),
    ],
)
async def test_unlabelled_lookup_runs_on_a_first_turn(turn: str, orders: list[str]) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # Unknown, the lookup answered nothing.
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", o) for o in orders]
    assert not result.get("pending_confirmation") and not result.get("pending_slots")
    assert not result.get("state_stack")


@pytest.mark.parametrize(
    ("turn", "served", "write", "order", "reason"),
    [
        (
            "查一下 ORD1001，退款 ORD1002，原因是损坏",
            [("query_order", "ORD1001")],
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "查一下 ORD1001，退货 ORD1002，原因是尺寸不合适",
            [("query_order", "ORD1001")],
            "return",
            "ORD1002",
            "尺寸不合适",
        ),
        (
            "麻烦查一下 ORD1001，退款 ORD1002，原因是损坏",
            [("query_order", "ORD1001")],
            "refund",
            "ORD1002",
            "损坏",
        ),
        (
            "ORD1001 在哪，退货 ORD1002，原因是尺寸不合适",
            [("query_order", "ORD1001")],
            "return",
            "ORD1002",
            "尺寸不合适",
        ),
        (
            "look up ORD1001, refund ORD1002 because damaged",
            [("query_order", "ORD1001")],
            "refund",
            "ORD1002",
            "damaged",
        ),
        ("ORD1001 到货了，退款 ORD1002，原因是损坏", [], "refund", "ORD1002", "损坏"),
        ("查不到 ORD1001，退货 ORD1002，原因是尺寸不合适", [], "return", "ORD1002", "尺寸不合适"),
        ("ORD1001 到货了吗，退款 ORD1002", [], "refund", "ORD1002", None),
        ("ORD1001 arrived and refund ORD1002", [], "refund", "ORD1002", None),
        (
            "ORD1001 arrived, refund ORD1002 because damaged",
            [],
            "refund",
            "ORD1002",
            "damaged",
        ),
        ("我收到的 ORD1001 是坏的，帮我退货 ORD1002", [], "return", "ORD1002", None),
    ],
)
async def test_lead_in_naming_another_order_is_no_part_of_the_request(
    turn: str,
    served: list[tuple[str, str]],
    write: str,
    order: str,
    reason: str | None,
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # Glued to the request, the lead-in's order was the order of the write.
    assert [(i, a["order_id"]) for i, a in calls] == served
    if reason is None:
        assert result["filled_slots"]["order_id"] == order and "reason" in result["pending_slots"]
    else:
        assert result["pending_confirmation"]["intent"] == write
        assert result["pending_confirmation"]["args"] == {"order_id": order, "reason": reason}
    assert not result.get("state_stack")
    if reason is None:
        return
    await invoke(graph, "确认")
    assert [(i, a["order_id"]) for i, a in calls] == served + [(write, order)]
    again = await invoke(graph, "确认")
    # Nothing of the lead-in stayed queued behind the request.
    assert [(i, a["order_id"]) for i, a in calls] == served + [(write, order)]
    assert not again.get("pending_confirmation")


async def test_lookup_of_several_orders_then_a_request_keeps_each_order() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "查一下 ORD1001 和 ORD1002，退款 ORD1003")
    assert [(i, a["order_id"]) for i, a in calls] == [
        ("query_order", "ORD1001"),
        ("query_order", "ORD1002"),
    ]
    assert result["filled_slots"]["order_id"] == "ORD1003" and "reason" in result["pending_slots"]
    assert not result.get("state_stack")


@pytest.mark.parametrize(
    "turn",
    [
        "查一下 ORD1001，退款 ORD1001，原因是损坏",
        "check ORD1001 and refund ORD1001 because damaged",
    ],
)
async def test_lookup_and_a_request_for_the_same_order_are_both_served(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # Glued to the request, the lookup was not served.
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert result["pending_confirmation"]["intent"] == "refund"
    assert result["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    assert not result.get("state_stack")
    await invoke(graph, "确认")
    assert [(i, a["order_id"]) for i, a in calls] == [
        ("query_order", "ORD1001"),
        ("refund", "ORD1001"),
    ]


@pytest.mark.parametrize(
    ("turn", "order"),
    [("查一下 ORD1001，退款", "ORD1001"), ("查一下 ORD1001，退货", "ORD1001")],
)
async def test_lookup_stays_with_a_request_that_names_no_order(turn: str, order: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The request has no order of its own: the lookup is where it names it.
    assert not calls and not result.get("pending_confirmation")
    assert result["filled_slots"]["order_id"] == order and result["pending_slots"] == ["reason"]


@pytest.mark.parametrize(
    ("turn", "first", "second"),
    [
        ("我要退货 ORD1001，再退款 ORD1002", "return", "refund"),
        ("退款 ORD1001，再退货 ORD1002", "refund", "return"),
        ("退货 ORD1001，接着退款 ORD1002", "return", "refund"),
        ("退货 ORD1001，还要退款 ORD1002", "return", "refund"),
        ("退货 ORD1001，也要退款 ORD1002", "return", "refund"),
    ],
)
async def test_each_write_after_a_sequencing_word_keeps_its_intent_and_order(
    turn: str, first: str, second: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # One frame read the turn as two writes of one intent over both orders:
    # the return was lost, and a refund was staged and run for ORD1001.
    assert result["intent"] == first and result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"] and not calls
    assert len(result["state_stack"]) == 1
    result = await invoke(graph, "尺寸不合适")
    assert result["pending_confirmation"]["intent"] == first
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "尺寸不合适"}
    result = await invoke(graph, "确认")
    assert [(i, a["order_id"]) for i, a in calls] == [(first, "ORD1001")]
    assert result["intent"] == second and result["filled_slots"] == {"order_id": "ORD1002"}
    result = await invoke(graph, "损坏")
    assert result["pending_confirmation"]["intent"] == second
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1002", "reason": "损坏"}
    await invoke(graph, "确认")
    assert [(i, a["order_id"]) for i, a in calls] == [(first, "ORD1001"), (second, "ORD1002")]
    again = await invoke(graph, "确认")
    assert len(calls) == 2 and not again.get("pending_confirmation")


@pytest.mark.parametrize(
    "turn", ["查一下 ORD1001，再查一下 ORD1002", "查一下 ORD1001，查一下 ORD1002"]
)
async def test_two_lookups_after_a_comma_are_both_served(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The second lookup stayed inside the first one's span.
    assert [(i, a["order_id"]) for i, a in calls] == [
        ("query_order", "ORD1001"),
        ("query_order", "ORD1002"),
    ]
    assert not result.get("pending_confirmation") and not result.get("pending_slots")
    assert not result.get("state_stack")


@pytest.mark.parametrize(
    "turn", ["查一下 ORD1001，再退款 ORD1002", "check ORD1001，再退款 ORD1002"]
)
async def test_lookup_then_a_request_after_a_sequencing_word_are_both_served(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1001")]
    assert result["intent"] == "refund" and result["filled_slots"] == {"order_id": "ORD1002"}
    assert result["pending_slots"] == ["reason"]
    result = await invoke(graph, "损坏")
    assert result["pending_confirmation"]["intent"] == "refund"
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1002", "reason": "损坏"}
    await invoke(graph, "确认")
    assert [(i, a["order_id"]) for i, a in calls] == [
        ("query_order", "ORD1001"),
        ("refund", "ORD1002"),
    ]


async def test_request_then_a_lookup_after_a_sequencing_word_are_both_served() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, "退货 ORD1001，再帮我查一下 ORD1002")
    assert result["intent"] == "return" and result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"]
    result = await invoke(graph, "尺寸不合适")
    assert result["pending_confirmation"]["intent"] == "return"
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "尺寸不合适"}
    await invoke(graph, "确认")
    # One frame asked for a second return's reason; the lookup was lost.
    served = [(i, a["order_id"]) for i, a in calls]
    assert ("return", "ORD1001") in served and ("query_order", "ORD1002") in served
    assert len(served) == 2
    again = await invoke(graph, "确认")
    assert len(calls) == 2 and not again.get("pending_confirmation")


@pytest.mark.parametrize("turn", ["不要退货了，再退款 ORD1002", "不退货了，再退款 ORD1002"])
async def test_request_after_a_declined_write_and_a_sequencing_word_is_served(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The refusal blocked the request after it: the turn read unknown.
    assert result["intent"] == "refund" and result["filled_slots"] == {"order_id": "ORD1002"}
    assert result["pending_slots"] == ["reason"] and not calls
    result = await invoke(graph, "损坏")
    assert result["pending_confirmation"]["intent"] == "refund"
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1002", "reason": "损坏"}
    await invoke(graph, "确认")
    assert [(i, a["order_id"]) for i, a in calls] == [("refund", "ORD1002")]


@pytest.mark.parametrize(
    "turn", ["如果 ORD1001 坏了，再退款 ORD1001", "我考虑一下，再退款 ORD1001"]
)
async def test_condition_and_lead_in_keep_a_sequenced_request_in_their_turn(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # Neither part opens a request of its own: nothing is staged or run.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("state_stack")


@pytest.mark.parametrize("turn", ["查一下 ORD1002", "check ORD1002"])
async def test_unlabelled_lookup_still_fills_the_order_of_a_waiting_read(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "查订单")
    await invoke(graph, turn)
    # The read that waits is the lookup itself: the order it names is its own.
    assert [(i, a["order_id"]) for i, a in calls] == [("query_order", "ORD1002")]


@pytest.mark.parametrize("first", ["退款", "查订单"])
@pytest.mark.parametrize("turn", ["return order ORD1002", "退货 ORD1002"])
async def test_write_request_for_another_order_is_no_order_answer(first: str, turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, first)
    result = await invoke(graph, turn)
    # The refund was prepared for ORD1002, or the order was only looked up:
    # the return was lost either way.
    assert not calls
    assert result["intent"] == "return"
    assert result["filled_slots"] == {"order_id": "ORD1002"}
    assert result["pending_slots"] == ["reason"]


@pytest.mark.parametrize(
    "turn",
    [
        "ORD1002",
        "订单号 ORD1002",
        "order ORD1002",
        "order ORD1002?",
        "my order is ORD1002",
        "it is ORD1002",
        "refund order ORD1002",
    ],
)
async def test_order_answer_still_fills_the_open_order_slot(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款")
    result = await invoke(graph, turn)
    assert not calls
    assert result["intent"] == "refund"
    assert result["filled_slots"] == {"order_id": "ORD1002"}
    assert result["pending_slots"] == ["reason"]


async def test_cancel_request_for_another_order_still_cancels() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款")
    result = await invoke(graph, "cancel order ORD1002")
    assert not calls
    assert not result.get("pending_confirmation") and not result.get("state_stack")
    assert not result.get("pending_slots")
    assert _cancelled_reply(result["response"])


@pytest.mark.parametrize(
    ("turn", "reason", "confirm", "intent"),
    [
        ("退货 ORD1001，原因是颜色不对", "颜色不对", "确认", "return"),
        ("退货 ORD1001，原因是不想要了", "不想要了", "确认", "return"),
        ("退货 ORD1001，因为不喜欢", "不喜欢", "确认", "return"),
        ("退款 ORD1001，因为不需要了", "不需要了", "确认", "refund"),
        (
            "Return order ORD1001, the reason is I do not like it",
            "I do not like it",
            "confirm",
            "return",
        ),
        ("Return order ORD1001 because I don't like it", "I don't like it", "confirm", "return"),
        (
            "Return order ORD1001 because I no longer need it",
            "I no longer need it",
            "confirm",
            "return",
        ),
        ("Refund order ORD1001 because I don't need it", "I don't need it", "confirm", "refund"),
        (
            "Return order ORD1001, reason:I do not like it",
            "I do not like it",
            "confirm",
            "return",
        ),
    ],
)
async def test_reason_stated_with_the_request_is_staged(
    turn: str, reason: str, confirm: str, intent: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # A negation or correction cue inside the reason sank the whole turn:
    # nothing was staged and nothing asked.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    await invoke(graph, confirm)
    assert [(name, args["order_id"]) for name, args in calls] == [(intent, "ORD1001")]


@pytest.mark.parametrize(
    ("turn", "confirm"),
    [
        # The refusal stands before the reason, or the reason defers the write.
        ("不退款 ORD1001，原因是颜色不对", "确认"),
        ("我不打算退货 ORD1001，因为不想要了", "确认"),
        ("I no longer want a refund for order ORD1001 because I do not like it", "confirm"),
        ("For some reason I do not want to return order ORD1001", "confirm"),
        ("退货 ORD1001，原因是损坏，明天再退", "确认"),
        ("Return order ORD1001 because I never got the right size, maybe later", "confirm"),
    ],
)
async def test_request_withheld_despite_its_stated_reason_stages_nothing(
    turn: str, confirm: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, turn)
    # Nothing is staged, asked or parked.
    assert not calls and not first.get("pending_confirmation")
    assert not first.get("pending_slots") and not first.get("state_stack")
    await invoke(graph, confirm)
    assert not calls


@pytest.mark.parametrize(
    ("turn", "confirm"),
    [
        ("退货 ORD1001，因为如果尺寸不合适就没法穿", "确认"),
        ("退款 ORD1001，原因是损坏，如果是质量问题请帮我退款", "确认"),
        ("Return order ORD1001 since I do not want it, if it is allowed", "confirm"),
    ],
)
async def test_condition_inside_the_stated_reason_keeps_the_write_waiting(
    turn: str, confirm: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, turn)
    # The turn asks whether the order's state may be looked up first.
    assert not calls and not first.get("pending_confirmation")
    assert first.get("admission_clarify")
    result = await invoke(graph, confirm)
    # The answer runs the lookup only; the write is still not staged.
    assert [name for name, _ in calls] == ["query_order"]
    assert not result.get("pending_confirmation")


@pytest.mark.parametrize(
    ("turn", "reason", "confirm", "intent"),
    [
        # A negator stands before the reason; the request after it is served.
        (
            "There is no reason to wait, refund order ORD1001 because it is broken",
            "it is broken",
            "confirm",
            "refund",
        ),
        (
            "Not because I changed my mind, refund order ORD1001",
            "I changed my mind",
            "confirm",
            "refund",
        ),
    ],
)
async def test_negator_before_the_stated_reason_withholds_nothing(
    turn: str, reason: str, confirm: str, intent: str
) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The reason was hidden, the clauses around it were joined with a space,
    # and "no" read as a refusal of the refund: nothing was staged and nothing
    # asked.
    assert not calls
    assert result["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": reason}
    await invoke(graph, confirm)
    assert [(name, args["order_id"]) for name, args in calls] == [(intent, "ORD1001")]


async def test_answer_before_the_request_withholds_nothing() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, "No, refund order ORD1001")
    # The clauses were joined with a space ("no refund"): the turn answered
    # nothing. The refund is taken up now and its reason is asked.
    assert not calls
    assert not first.get("pending_confirmation") and first["pending_slots"] == ["reason"]
    await invoke(graph, "it is broken")
    result = await invoke(graph, "confirm")
    assert not result.get("pending_confirmation")
    assert [(name, args["order_id"]) for name, args in calls] == [("refund", "ORD1001")]
    assert calls[0][1]["reason"] == "broken"


async def test_denied_quoted_reason_withholds_no_request() -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, 'It is not "because I changed my mind", refund order ORD1001')
    # The quoted reason was hidden, the clauses around it were joined with a
    # space, and "not" read as a refusal of the refund.
    assert not calls
    assert result["pending_confirmation"]["args"]["order_id"] == "ORD1001"
    await invoke(graph, "confirm")
    assert [(name, args["order_id"]) for name, args in calls] == [("refund", "ORD1001")]


@pytest.mark.parametrize(
    ("turn", "asked"),
    [
        # The rule leg takes the word of asking off a how-to question itself.
        ("请问，怎么退款", "怎么退款"),
        ("请问一下，怎么退货", "怎么退货"),
        ("请问，退款流程是什么，要多久", "退款流程是什么，要多久"),
        # It leaves an apology and an English lead with the how-to question.
        ("不好意思，怎么取消退款", "不好意思，怎么取消退款"),
        ("excuse me, how do I cancel the refund?", "excuse me, how do I cancel the refund?"),
        # A question about the policy of the task keeps the end it was given.
        ("请问，退款流程是什么？", "退款流程是什么？"),
        ("请问，退款流程是什么，取消退款要收费吗", "退款流程是什么，取消退款要收费吗"),
        ("好的，请问取消退款要收费吗", "请问取消退款要收费吗"),
        ("取消退款要收费吗？谢谢", "取消退款要收费吗？"),
    ],
)
async def test_the_knowledge_lane_is_asked_for_the_question_as_the_turn_gave_it(
    turn: str, asked: str
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The question is asked for without the word that only introduces it, as
    # the rule leg asks for a how-to question; the question itself is the
    # question as the customer typed it.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(asked)


@pytest.mark.parametrize(
    "turn",
    [
        "请问，怎么退货",
        "请问，退款要多久",
        "请问一下，怎么取消退款",
        "我想问一下，怎么退货",
        "麻烦请问一下，怎么退货",
        "嗯，请问，怎么退货",
        "不好意思，请问，怎么退货",
        "好的，请问，退款要多久",
    ],
)
async def test_a_question_after_a_word_of_asking_fills_no_open_slot(turn: str) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001")
    result = await invoke(graph, turn)
    # The word introduces the question and is no answer of the prompt. Read
    # alone, and behind a filler, it was a text without a label: beside the
    # open prompt it was kept as the answer of the prompt, and the refund was
    # staged with the word as its reason.
    assert not calls and not result.get("pending_confirmation")
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY[turn])
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_slots")
    # The task waits behind the answer with its reason still to be given.
    after = await invoke(graph, "确认")
    assert not calls and not after.get("pending_confirmation")
    assert "reason" in (after.get("pending_slots") or [])
    staged = await invoke(graph, "损坏")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "损坏"}
    await invoke(graph, "确认")
    assert [(name, args["order_id"]) for name, args in calls] == [("refund", "ORD1001")]


@pytest.mark.parametrize(
    "turn",
    ["请问，退款 ORD1002", "我想问一下，退款 ORD1002", "请问一下，退款 ORD1002"],
)
async def test_a_request_after_a_word_of_asking_beside_an_open_prompt_opens_its_own(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001")
    result = await invoke(graph, turn)
    # The request is read as without the word: the second refund asks for its
    # own reason and the first one waits. Beside the open prompt, the word was
    # kept as the answer of the prompt: the refund of the first order was
    # staged with the word as its reason, and the request waited behind it.
    assert not calls and not faq.match.await_count
    assert not result.get("pending_confirmation")
    assert result["pending_slots"] == ["reason"]
    assert len(result.get("state_stack") or []) == 1
    staged = await invoke(graph, "损坏")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1002", "reason": "损坏"}
    await invoke(graph, "确认")
    assert [(name, args["order_id"]) for name, args in calls] == [("refund", "ORD1002")]


@pytest.mark.parametrize(
    "turn",
    ["请问，查一下 ORD1002", "请问，帮我查一下 ORD1002", "请问查一下 ORD1002"],
)
async def test_a_lookup_after_a_word_of_asking_beside_an_open_prompt_is_not_lost(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001")
    result = await invoke(graph, turn)
    # The lookup is read as without the word and runs at once. Beside the open
    # prompt, the word was kept as the answer of the prompt: the refund was
    # staged with the word as its reason, and the lookup waited behind it.
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1002")]
    assert not faq.match.await_count and not result.get("pending_confirmation")
    assert not result.get("pending_slots")
    # The task waits behind the read with its reason still to be given.
    after = await invoke(graph, "确认")
    assert len(calls) == 1
    assert "reason" in (after.get("pending_slots") or [])


@pytest.mark.parametrize(
    "turn", ["好的，请问，怎么退货", "好的，请问，退款要多久", "嗯，请问，怎么退货"]
)
async def test_a_question_after_a_filler_and_a_word_of_asking_keeps_the_write_waiting(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001，原因是损坏")
    result = await invoke(graph, turn)
    # The question is answered as asked and the write waits behind it. Behind
    # the acknowledgement or the filler, the word read as the confirm word:
    # the notice of the write came back in the place of the answer, and the
    # word after it ran the write.
    assert not calls and not result.get("pending_confirmation")
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY[turn])
    assert not _cancelled_reply(result["response"])
    assert len(result.get("state_stack") or []) == 1
    after = await invoke(graph, "确认")
    assert not calls and after.get("pending_confirmation")


@pytest.mark.parametrize(
    "turn", ["好的，请问，怎么退货", "好的，请问，退款要多久", "嗯，请问，怎么退货"]
)
async def test_a_question_after_a_filler_and_a_word_of_asking_keeps_the_check_proposed(
    turn: str,
) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, "如果物品损坏，退款 ORD1001，原因是缺陷")
    result = await invoke(graph, turn)
    # The question is answered and the check stays proposed for the word, as
    # behind the question without the word. Behind the acknowledgement or the
    # filler, the word read as the confirm word and ran the check.
    assert not calls
    assert "FAQ answer:" in result["response"]
    faq.match.assert_awaited_once_with(_ASKED_QUERY[turn])
    assert not _cancelled_reply(result["response"])
    assert not result.get("pending_slots") and not result.get("pending_confirmation")
    assert not result.get("state_stack")
    proposal = result.get("pending_admission_request") or {}
    asked = first.get("pending_admission_request") or {}
    assert proposal.get("query") == asked.get("query")
    assert proposal.get("verdict") == asked.get("verdict")
    after = await invoke(graph, "确认")
    assert after["intent"] == "query_order"
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    assert not after.get("pending_admission_request")


# Every way of asking, alone; with the question mark; behind an
# acknowledgement or thanks.
_BARE_WAYS_OF_ASKING = [
    *WAYS_OF_ASKING,
    "请问？",
    "问一下？",
    "好的，请问",
    "好的，问一下",
    "请问，谢谢",
]


@pytest.mark.parametrize("turn", _BARE_WAYS_OF_ASKING)
async def test_a_word_of_asking_alone_fills_no_open_slot(turn: str) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001")
    result = await invoke(graph, turn)
    # The word alone states nothing and is no answer of the prompt. Beside the
    # open prompt it was kept as the answer of the prompt: the refund was
    # staged with the word as its reason, and the word typed after it ran it.
    assert not calls and not faq.match.await_count
    assert not result.get("pending_confirmation")
    assert result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"]
    # The prompt is put again.
    assert _asks_reason(result["slot_prompt"])
    staged = await invoke(graph, "损坏")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "损坏"}
    await invoke(graph, "确认")
    assert [(name, args["order_id"]) for name, args in calls] == [("refund", "ORD1001")]


@pytest.mark.parametrize("turn", [*WAYS_OF_ASKING, "请问？", "问一下？"])
async def test_a_word_of_asking_alone_is_no_order_id(turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "我想要退款")
    result = await invoke(graph, turn)
    # The word alone is no order number: the prompt for it stays open, for
    # every way of asking and with the question mark.
    assert not calls and not result.get("pending_confirmation")
    assert not result.get("filled_slots")
    assert result["pending_slots"] == ["order_id", "reason"]


@pytest.mark.parametrize(
    ("first", "turn"),
    [
        ("退货 ORD1001", "请问"),
        ("退货 ORD1001", "问一下"),
        ("投诉 ORD1001", "请问"),
        ("投诉 ORD1001", "请问？"),
        ("我想要退款", "问一下"),
        ("我想要退款", "请问？"),
    ],
)
async def test_a_word_of_asking_alone_fills_no_slot_of_any_task(first: str, turn: str) -> None:
    graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    asked = await invoke(graph, first)
    result = await invoke(graph, turn)
    # The same at the reason prompt of a return, at the category prompt of a
    # complaint and at the prompt for the order number.
    assert not calls and not result.get("pending_confirmation")
    assert result["pending_slots"] == asked["pending_slots"]
    assert result["filled_slots"] == asked["filled_slots"]
    assert result["slot_prompt"] == asked["slot_prompt"]


@pytest.mark.parametrize(
    "turn",
    [
        "请问",
        "请问？",
        "问一下？",
        "问一下",
        "不好意思",
        "我想问一下",
        "麻烦问一下",
        "顺便问一下",
        "好的，问一下",
        # Politeness alone with the question mark: it went to the knowledge lane.
        "please?",
        "thanks?",
    ],
)
async def test_a_word_of_asking_alone_keeps_the_proposed_check(turn: str) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    first = await invoke(graph, "如果物品损坏，退款 ORD1001，原因是缺陷")
    result = await invoke(graph, turn)
    # The word alone answers the question neither way. The reply was empty;
    # with the question mark the word went to the knowledge lane as a
    # question of its own. The question is put again, as it is for "not sure".
    assert not calls and not faq.match.await_count
    proposal = result.get("pending_admission_request") or {}
    asked = first.get("pending_admission_request") or {}
    assert proposal.get("query") == asked.get("query")
    assert proposal.get("verdict") == asked.get("verdict")
    assert result.get("admission_clarify")
    after = await invoke(graph, "确认")
    assert [(name, args["order_id"]) for name, args in calls] == [("query_order", "ORD1001")]
    assert not after.get("pending_admission_request")


@pytest.mark.parametrize(
    "turn", ["请问？", "请问一下？", "问一下？", "please?", "thanks?", "continue?"]
)
async def test_a_turn_of_words_without_an_answer_is_no_knowledge_question(turn: str) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    result = await invoke(graph, turn)
    # The question mark sent the bare word to the knowledge lane as a
    # question of its own: a miss there answers that nothing was found and
    # records a gap in the knowledge. The word states no question.
    assert not calls
    assert not faq.match.await_count
    assert "FAQ answer:" not in result["response"]


@pytest.mark.parametrize("turn", ["please?", "thanks?", "continue?", "好的？", "是的？"])
async def test_a_marked_word_without_an_answer_fills_no_open_slot(turn: str) -> None:
    graph, calls, faq, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
    await invoke(graph, "退款 ORD1001")
    result = await invoke(graph, turn)
    # The question mark made the bare word an answer: the refund was staged
    # with "please?" or "好的" as its reason. The word asks a repeat and
    # states nothing; the prompt is put again.
    assert not calls and not faq.match.await_count
    assert not result.get("pending_confirmation")
    assert result["filled_slots"] == {"order_id": "ORD1001"}
    assert result["pending_slots"] == ["reason"]
    assert _asks_reason(result["slot_prompt"])
    staged = await invoke(graph, "损坏")
    assert staged["pending_confirmation"]["args"] == {"order_id": "ORD1001", "reason": "损坏"}
    await invoke(graph, "确认")
    assert [(name, args["order_id"]) for name, args in calls] == [("refund", "ORD1001")]
