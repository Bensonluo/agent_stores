"""Task terminality: an executed task is never suspended or resumed.

Doctrine (double-execution risk): once a task's tool has actually run —
a refund executed via confirm, an order query run directly, an agent
loop firing a tool — the task is terminal. It must not be pushed onto
the intent-switch stack and must never be auto-resumed by an
unrecognized message: resurrecting an executed irreversible action
risks a second refund the user never asked for.

Companion contract (no silent hijack): an "unknown" classification is
never a resume signal. Unrecognized input is answered on the direct
tier with a visible hint about the suspended task; resume happens only
on an affirmative ("确认" / "继续") or by restating the task.
"""

import re
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.runnables import RunnableConfig

from app.models.enums.intent import Intent
from app.services.agent import AgentResult
from app.services.dialogue.nodes import NodeFactory
from app.services.dialogue.state import DialogueState
from app.services.dialogue.tools import create_default_tool_registry
from app.services.intent.base import IntentResult
from app.services.intent.rule_based import RuleBasedIntentDetector
from app.tests.integration.test_multi_intent_queue import invoke, setup_graph


def _make_factory(**overrides: Any) -> NodeFactory:
    """NodeFactory with stub services; task-relevant services injectable."""
    intent_detector = Mock()
    intent_detector.detect_with_confidence = AsyncMock()
    kwargs: dict[str, Any] = {
        "intent_detector": intent_detector,
        "slot_filler": Mock(),
        "tool_registry": create_default_tool_registry(),
        "retrieval_pipeline": {},
        "llm_service": None,
        "guardrail_service": None,
        "graph_retrieval_service": None,
    }
    kwargs.update(overrides)
    return NodeFactory(**kwargs)


_CJK = re.compile(r"[一-鿿]")


def _detector_returning(intent: Intent, confidence: float = 0.9) -> Mock:
    detector = Mock()
    detector.detect_with_confidence = AsyncMock(
        return_value=IntentResult(intent=intent, confidence=confidence)
    )
    return detector


# ── The terminal flag: set wherever a tool actually runs ──────────────────


class TestExecutedFlagProducers:
    async def test_confirm_executing_staged_action_marks_task_executed(self):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "confirm",
            "message": "确认",
            "user_id": 1,
            "pending_confirmation": {
                "intent": "refund",
                "args": {"order_id": "ORD1001", "reason": "质量问题"},
            },
        }
        updates = await factory._handle_meta_intent(state)

        assert updates["task_executed"] is True

    async def test_confirm_failure_still_marks_task_executed(self):
        """The tool ran and was refused (unknown order) — still terminal:
        re-running it can only produce the same failure or worse."""
        factory = _make_factory()

        state: DialogueState = {
            "intent": "confirm",
            "message": "确认",
            "user_id": 1,
            "pending_confirmation": {
                "intent": "refund",
                "args": {"order_id": "ORD9999", "reason": "质量问题"},
            },
        }
        updates = await factory._handle_meta_intent(state)

        assert "error" in updates["tool_result"]
        assert updates["task_executed"] is True

    async def test_direct_tool_run_marks_task_executed(self):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "query_order",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": [],
            "user_id": 1,
        }
        updates = await factory.execute_tool_node(state)

        assert updates["tool_result"]["status"] == "shipped"
        assert updates["task_executed"] is True

    async def test_direct_tool_run_records_executed_tools_audit(self):
        """A directly-run reversible tool must leave the same audit shape
        the meta-confirm branch (1525b69) and the agent path record —
        an executed query_order/complaint invisible to the per-turn
        audit is unauditable (review 2026-09-26 #9, same class). Found
        by the routing eval: task turns grounded answers in tool
        results while executed_tools stayed empty."""
        factory = _make_factory()

        state: DialogueState = {
            "intent": "query_order",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": [],
            "user_id": 1,
        }
        updates = await factory.execute_tool_node(state)

        audit = updates.get("executed_tools")
        assert isinstance(audit, list) and len(audit) == 1
        assert audit[0]["tool"] == "query_order_status"
        assert audit[0]["ok"] is True
        assert audit[0]["args"] == {"order_id": "ORD1001"}
        assert "shipped" in audit[0]["summary"]

    async def test_failed_direct_tool_run_records_failed_audit_entry(self):
        """A refused tool run is still an execution attempt — recorded
        with ok=False, mirroring the meta-confirm failure branch."""
        factory = _make_factory()

        state: DialogueState = {
            "intent": "query_order",
            # Wrong-owner order: the demo registry refuses the lookup.
            "filled_slots": {"order_id": "ORD9999"},
            "pending_slots": [],
            "user_id": 1,
        }
        updates = await factory.execute_tool_node(state)

        audit = updates.get("executed_tools")
        assert isinstance(audit, list) and len(audit) == 1
        assert audit[0]["ok"] is False
        assert updates["task_executed"] is True

    async def test_agent_tool_run_marks_task_executed(self):
        agent = Mock()
        agent.run = AsyncMock(
            return_value=AgentResult(
                response="已为您查询订单。",
                tool_trace=[{"tool": "query_order_status", "ok": True}],
            )
        )
        factory = _make_factory(agent_service=agent)

        updates = await factory.handle_agent_node({"message": "查订单", "user_id": 1})

        assert updates["task_executed"] is True

    async def test_agent_run_without_tools_does_not_mark_executed(self):
        agent = Mock()
        agent.run = AsyncMock(return_value=AgentResult(response="好的"))
        factory = _make_factory(agent_service=agent)

        updates = await factory.handle_agent_node({"message": "退款怎么办", "user_id": 1})

        assert not updates.get("task_executed")

    async def test_staging_reopens_the_task(self):
        """Staging (not executing) a new irreversible action means the
        task is back in flight — it must be suspendable/resumable again."""
        factory = _make_factory()

        state: DialogueState = {
            "intent": "refund",
            "filled_slots": {"order_id": "ORD1001", "reason": "质量问题"},
            "pending_slots": [],
            "task_executed": True,
            "user_id": 1,
        }
        updates = await factory.execute_tool_node(state)

        assert updates["pending_confirmation"]["args"]["order_id"] == "ORD1001"
        assert updates["task_executed"] is False


# ── handle_switch: executed tasks are not suspended ───────────────────────


class TestExecutedTaskNotSuspended:
    async def test_switch_after_execution_does_not_push(self):
        """The live-bug shape: refund executed (failed lookup), user asks
        for a human — the executed task must not land on the stack."""
        factory = _make_factory()

        state: DialogueState = {
            "intent": "handoff",
            "prev_intent": "refund",
            "filled_slots": {"order_id": "1111", "reason": "不好吃"},
            "pending_slots": [],
            "task_executed": True,
        }
        updates = await factory.handle_switch_node(state)

        assert "state_stack" not in updates
        assert updates["filled_slots"] == {}
        assert updates["pending_confirmation"] is None
        assert updates["task_executed"] is False

    @pytest.mark.parametrize(
        "destination",
        ["return", "query_order", "track_shipping", "complaint", "handoff", "unknown"],
    )
    async def test_executed_refund_is_terminal_for_high_risk_module_switch(self, destination: str):
        """Once refund executed, any abrupt switch away must not make it resumable."""
        factory = _make_factory()
        state: DialogueState = {
            "intent": destination,
            "prev_intent": "refund",
            "task_executed": True,
            "filled_slots": {"order_id": "ORD1001", "reason": "质量问题"},
            "pending_slots": [],
            "pending_confirmation": {
                "intent": "refund",
                "args": {"order_id": "ORD1001", "reason": "质量问题"},
            },
        }
        updates = await factory.handle_switch_node(state)

        assert "state_stack" not in updates
        assert updates["pending_confirmation"] is None
        assert updates["filled_slots"] == {}
        assert updates["task_executed"] is False

    async def test_switch_still_suspends_inflight_task(self):
        """A task that has NOT executed (mid-collection) is still pushed,
        so the documented switch/resume feature keeps working."""
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "refund",
            "filled_slots": {"order_id": "ORD1001"},
            "pending_slots": ["reason"],
        }
        updates = await factory.handle_switch_node(state)

        stack = updates["state_stack"]
        assert len(stack) == 1
        assert stack[0]["intent"] == "refund"
        assert stack[0]["filled_slots"] == {"order_id": "ORD1001"}

    async def test_suspending_a_task_discards_its_staged_action(self):
        """A staged (not yet confirmed) action belongs to the turn it was
        staged in. Suspend the task → discard the staging: a later bare
        "好的" must never execute a refund the user abandoned. Resuming
        the task re-stages and re-asks, which is the safe direction."""
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "refund",
            "filled_slots": {"order_id": "ORD1001", "reason": "质量问题"},
            "pending_slots": [],
            "pending_confirmation": {"intent": "refund", "args": {"order_id": "ORD1001"}},
        }
        updates = await factory.handle_switch_node(state)

        assert updates["pending_confirmation"] is None
        assert updates["state_stack"][0]["intent"] == "refund"


# ── Intent detection: unknown never resumes ───────────────────────────────


class TestUnknownNeverResumes:
    async def test_unknown_after_suspension_is_answered_not_resumed(self):
        factory = _make_factory()
        factory._intent_detector = _detector_returning(Intent.UNKNOWN)

        state: DialogueState = {
            "message": "今天天气如何",
            "prev_intent": "handoff",
            "state_stack": [
                {"intent": "refund", "filled_slots": {"order_id": "1111"}, "pending_slots": []}
            ],
        }
        updates = await factory.detect_intent_node(state)

        assert updates["intent"] == "unknown"

    async def test_affirmative_still_resumes_suspended_task(self):
        """ "继续" (confirm) remains the documented way back into a
        suspended task — B must not break the resume feature."""
        factory = _make_factory()
        factory._intent_detector = _detector_returning(Intent.CONFIRM)

        state: DialogueState = {
            "message": "继续",
            "prev_intent": "handoff",
            "state_stack": [
                {"intent": "refund", "filled_slots": {"order_id": "1111"}, "pending_slots": []}
            ],
        }
        updates = await factory.detect_intent_node(state)

        assert updates["intent"] == "refund"

    async def test_unknown_mid_collection_is_still_a_slot_answer(self):
        """Inside an active slot collection, unknown short input is the
        user answering the prompt — unchanged by this contract."""
        factory = _make_factory()
        factory._intent_detector = _detector_returning(Intent.UNKNOWN)

        # At detection time the checkpoint's "intent" still holds the
        # previous turn's classification — that is what the node reads
        # as the in-flight task.
        state: DialogueState = {
            "message": "不好吃",
            "intent": "refund",
            "filled_slots": {"order_id": "1111"},
            "pending_slots": ["reason"],
        }
        updates = await factory.detect_intent_node(state)

        assert updates["intent"] == "refund"


# ── Direct tier: surface the suspended task instead of hijacking ─────────


class TestDirectAnswerShowsResumeHint:
    async def test_direct_response_appends_resume_hint(self):
        factory = _make_factory()

        state: DialogueState = {
            "message": "今天天气如何",
            "intent": "unknown",
            "state_stack": [{"intent": "refund", "filled_slots": {}, "pending_slots": []}],
        }
        updates = await factory.direct_response_node(state)

        assert "退款" in updates["response"]
        assert "进行中" in updates["response"]

    async def test_direct_response_without_stack_has_no_hint(self):
        factory = _make_factory()

        state: DialogueState = {"message": "你好呀", "intent": "chitchat"}
        updates = await factory.direct_response_node(state)

        assert "进行中" not in updates["response"]

    @pytest.mark.parametrize(
        ("suspended", "display"),
        [
            ("refund", "Refund"),
            ("return", "Return"),
            ("query_order", "Order lookup"),
            ("track_shipping", "Shipping tracking"),
            ("complaint", "Complaint"),
        ],
    )
    async def test_english_turn_gets_the_hint_in_english(self, suspended: str, display: str):
        """The hint follows the language of the turn and names the task as the
        English confirmation names it."""
        factory = _make_factory()

        state: DialogueState = {
            "message": "Where is the weather?",
            "intent": "unknown",
            "state_stack": [{"intent": suspended, "filled_slots": {}, "pending_slots": []}],
        }
        updates = await factory.direct_response_node(state)

        assert f"your {display} task is still in progress" in updates["response"]
        assert not _CJK.search(updates["response"])


# ── Full graph: the hint follows the language of the turn ────────────────────


class TestAnswerNamesTheSuspendedTaskInTheTurnLanguage:
    @pytest.mark.parametrize(
        ("first", "turn", "hint"),
        [
            (
                "Refund order ORD1001",
                "Where is order ORD1002?",
                '(Note: your Refund task is still in progress. Reply "confirm" to continue it.)',
            ),
            (
                "Return order ORD1001",
                "Track order ORD1002 please",
                '(Note: your Return task is still in progress. Reply "confirm" to continue it.)',
            ),
            (
                "退款 ORD1001",
                "查一下 ORD1002 到哪了",
                "（提示：您还有一个进行中的退款任务，随时可以继续。）",
            ),
        ],
    )
    async def test_hint_follows_the_language_of_the_turn(
        self, first: str, turn: str, hint: str
    ) -> None:
        graph, _, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        await invoke(graph, first)
        result = await invoke(graph, turn)

        response = result["response"]
        assert hint in response
        # An English customer is answered in English alone; the Chinese hint
        # keeps its wording.
        assert bool(_CJK.search(response)) == hint.startswith("（")


# ── Full graph: the live-demo regression, end to end ─────────────────────


class TestLiveBugRegression:
    async def test_weather_after_executed_refund_and_handoff(self):
        """The exact live-demo sequence: stage refund (order 1111) →
        confirm → tool fails → ask for a human → ask about the weather.
        The weather turn must NOT re-stage the executed refund."""
        from app.services.dialogue.graph import build_dialogue_graph

        detector = Mock()
        detector.detect_with_confidence = AsyncMock(
            side_effect=[
                IntentResult(intent=Intent.REFUND, confidence=0.99),
                IntentResult(intent=Intent.CONFIRM, confidence=0.99),
                IntentResult(intent=Intent.HANDOFF, confidence=0.99),
                IntentResult(intent=Intent.UNKNOWN, confidence=0.3),
            ]
        )
        graph = build_dialogue_graph(
            intent_detector=detector,
            slot_filler=None,
            tool_registry=create_default_tool_registry(),
            retrieval_pipeline={},
            llm_service=None,
        )
        config: RunnableConfig = {"configurable": {"thread_id": "weather-regression-1"}}

        turn1 = await graph.ainvoke(
            {
                "message": "我要退款，订单号1111，原因是不好吃",
                "session_id": 1,
                "user_id": 1,
            },
            config,
        )
        assert turn1["pending_confirmation"]["args"]["order_id"] == "1111"

        turn2 = await graph.ainvoke({"message": "确认"}, config)
        assert turn2["pending_confirmation"] is None
        assert "error" in turn2["tool_result"]  # order 1111 does not exist

        turn3 = await graph.ainvoke({"message": "那我要人工"}, config)
        assert turn3["intent"] == "handoff"
        assert turn3.get("state_stack") in (None, [])

        turn4 = await graph.ainvoke({"message": "今天天气如何"}, config)
        assert "即将为您执行" not in turn4["response"]
        assert not turn4.get("pending_confirmation")
        assert turn4.get("state_stack") in (None, [])


# ── handle_switch: a parked task after a task of its own intent ran ──────


_PARKED = {
    "intent": "return",
    "filled_slots": {"order_id": "ORD1001", "reason": "损坏"},
    "pending_slots": [],
}


class TestParkedTaskAfterATaskOfItsIntentRan:
    """ "退货 ORD1001" was staged, then parked by "退货 ORD1002". That return
    ran, and the turn that resumes the parked one found the turn before to
    be a task of the same intent: one task, so the frame on the stack was
    not looked for. The frame stayed, the word started an empty task, and
    later the frame staged the return again after it had been made by hand.
    A task that ran is terminal; its slots are not the task the turn
    continues."""

    @pytest.mark.parametrize(
        ("message", "read_as"),
        [
            ("确认", "confirm"),
            ("好的", "confirm"),
            ("退货 ORD1001", "return"),
            ("我要退货", "return"),
        ],
    )
    async def test_word_or_restated_task_resumes_the_parked_frame(self, message, read_as):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "return",
            "message": message,
            "request_detection": {"intent": read_as, "confidence": 1.0},
            "filled_slots": {"order_id": "ORD1002", "reason": "尺寸不合适"},
            "pending_slots": [],
            "task_executed": True,
            "state_stack": [dict(_PARKED)],
        }
        updates = await factory.handle_switch_node(state)

        assert updates["state_stack"] == []
        assert updates["filled_slots"] == {"order_id": "ORD1001", "reason": "损坏"}
        assert updates["pending_slots"] == []
        assert updates["task_executed"] is False

    async def test_request_for_another_order_is_a_new_task(self):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "return",
            "message": "退货 ORD1003",
            "filled_slots": {"order_id": "ORD1002", "reason": "尺寸不合适"},
            "pending_slots": [],
            "task_executed": True,
            "state_stack": [dict(_PARKED)],
        }
        updates = await factory.handle_switch_node(state)

        assert "state_stack" not in updates
        assert updates["filled_slots"] == {}
        assert updates["pending_slots"] == []

    async def test_word_does_not_take_a_queued_request(self):
        factory = _make_factory()
        queued = {**_PARKED, "filled_slots": {"order_id": "ORD1004"}, "queued_from": "multi_intent"}

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "return",
            "message": "确认",
            "request_detection": {"intent": "confirm", "confidence": 1.0},
            "filled_slots": {"order_id": "ORD1002", "reason": "尺寸不合适"},
            "pending_slots": [],
            "task_executed": True,
            "state_stack": [dict(_PARKED), queued],
        }
        updates = await factory.handle_switch_node(state)

        assert updates["state_stack"] == [queued]
        assert updates["filled_slots"] == {"order_id": "ORD1001", "reason": "损坏"}

    async def test_word_with_nothing_parked_starts_no_task(self):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "return",
            "message": "确认",
            "request_detection": {"intent": "confirm", "confidence": 1.0},
            "filled_slots": {"order_id": "ORD1002", "reason": "尺寸不合适"},
            "pending_slots": [],
            "task_executed": True,
        }
        updates = await factory.handle_switch_node(state)

        assert "state_stack" not in updates
        assert updates["filled_slots"] == {}
        assert updates["pending_slots"] == []


# ── Full graph: a write parked by a write of its kind, end to end ─────────


def _writes(calls) -> list[tuple[str, str]]:
    return [(intent, args["order_id"]) for intent, args in calls if intent in {"refund", "return"}]


class TestParkedWriteAfterAWriteOfItsKindRan:
    @pytest.mark.parametrize(
        ("first", "second", "reason", "first_reason", "word", "intent"),
        [
            ("退货 ORD1001", "退货 ORD1002", "尺寸不合适", "损坏", "确认", "return"),
            ("退款 ORD1001", "退款 ORD1002", "尺寸不合适", "损坏", "确认", "refund"),
            ("退货 ORD1001", "退货 ORD1002", "尺寸不合适", "损坏", "好的", "return"),
            (
                "Return order ORD1001",
                "Return order ORD1002",
                "wrong size",
                "damaged",
                "confirm",
                "return",
            ),
            (
                "Refund order ORD1001",
                "Refund order ORD1002",
                "it arrived late",
                "damaged",
                "confirm",
                "refund",
            ),
        ],
    )
    async def test_word_resumes_the_parked_write(
        self, first, second, reason, first_reason, word, intent
    ):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (first, first_reason, second, reason, word):
            await invoke(graph, message)
        assert _writes(calls) == [(intent, "ORD1002")]

        resumed = await invoke(graph, word)

        assert _writes(calls) == [(intent, "ORD1002")]
        assert resumed["pending_confirmation"]["args"] == {
            "order_id": "ORD1001",
            "reason": first_reason,
        }
        assert resumed["state_stack"] == []

        await invoke(graph, word)
        assert _writes(calls) == [(intent, "ORD1002"), (intent, "ORD1001")]

    @pytest.mark.parametrize(
        ("first", "second", "reason", "first_reason", "word"),
        [
            ("退货 ORD1001", "退货 ORD1002", "尺寸不合适", "损坏", "确认"),
            ("Return order ORD1001", "Return order ORD1002", "wrong size", "damaged", "confirm"),
        ],
    )
    async def test_request_stated_again_resumes_the_parked_write(
        self, first, second, reason, first_reason, word
    ):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (first, first_reason, second, reason, word):
            await invoke(graph, message)

        again = await invoke(graph, first)

        assert _writes(calls) == [("return", "ORD1002")]
        assert again["pending_confirmation"]["args"] == {
            "order_id": "ORD1001",
            "reason": first_reason,
        }
        assert again["state_stack"] == []

        await invoke(graph, word)
        assert _writes(calls) == [("return", "ORD1002"), ("return", "ORD1001")]

    async def test_resumed_write_leaves_no_frame_to_stage_it_again(self):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (
            "退货 ORD1001",
            "损坏",
            "退货 ORD1002",
            "尺寸不合适",
            "确认",
            "确认",
            "确认",
        ):
            await invoke(graph, message)
        assert _writes(calls) == [("return", "ORD1002"), ("return", "ORD1001")]

        await invoke(graph, "查一下 ORD1003")
        after = await invoke(graph, "确认")

        assert after.get("pending_confirmation") is None
        assert after.get("state_stack") in (None, [])
        assert _writes(calls) == [("return", "ORD1002"), ("return", "ORD1001")]

    async def test_request_for_another_order_leaves_the_parked_write(self):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in ("退货 ORD1001", "损坏", "退货 ORD1002", "尺寸不合适", "确认"):
            await invoke(graph, message)

        other = await invoke(graph, "退货 ORD1003")

        assert other["pending_slots"] == ["reason"]
        assert [frame["filled_slots"]["order_id"] for frame in other["state_stack"]] == ["ORD1001"]

        for message in ("尺寸不合适", "确认"):
            await invoke(graph, message)
        assert _writes(calls) == [("return", "ORD1002"), ("return", "ORD1003")]

        resumed = await invoke(graph, "确认")

        assert resumed["pending_confirmation"]["args"]["order_id"] == "ORD1001"
        assert resumed["state_stack"] == []

    async def test_word_leaves_a_queued_request_for_its_own_turn(self):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (
            "退货 ORD1001",
            "损坏",
            "退货 ORD1002，另外查一下 ORD1003",
            "尺寸不合适",
            "确认",
        ):
            await invoke(graph, message)

        resumed = await invoke(graph, "确认")

        assert resumed["pending_confirmation"]["args"]["order_id"] == "ORD1001"
        assert [frame.get("queued_from") for frame in resumed["state_stack"]] == ["multi_intent"]

    @pytest.mark.parametrize(
        ("first", "second", "reason", "first_reason", "word"),
        [
            ("退货 ORD1001", "退款 ORD1002", "尺寸不合适", "损坏", "确认"),
            ("Return order ORD1001", "Refund order ORD1002", "late", "damaged", "confirm"),
        ],
    )
    async def test_write_parked_by_another_kind_resumes_as_before(
        self, first, second, reason, first_reason, word
    ):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (first, first_reason, second, reason, word):
            await invoke(graph, message)

        resumed = await invoke(graph, word)

        assert resumed["pending_confirmation"]["args"] == {
            "order_id": "ORD1001",
            "reason": first_reason,
        }
        assert resumed["state_stack"] == []


# ── handle_switch: a parked task restated while another of its intent is open ──


class TestParkedTaskRestatedWhileAnotherOfItsIntentIsOpen:
    """ "退货 ORD1001" was staged and parked by "退货 ORD1002", which stopped at
    its reason prompt. The user states the first request again. The turn named
    another order than the open task, and that alone kept the frame from being
    looked for: a new task asked for the reason again, and the frame stayed on
    the stack after the request it held had run its own way."""

    async def test_restated_order_resumes_the_parked_frame(self):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "return",
            "message": "退货 ORD1001",
            "filled_slots": {"order_id": "ORD1002"},
            "pending_slots": ["reason"],
            "task_executed": False,
            "state_stack": [dict(_PARKED)],
        }
        updates = await factory.handle_switch_node(state)

        assert updates["filled_slots"] == {"order_id": "ORD1001", "reason": "损坏"}
        assert updates["pending_slots"] == []
        assert [(frame["intent"], frame["filled_slots"]) for frame in updates["state_stack"]] == [
            ("return", {"order_id": "ORD1002"})
        ]

    async def test_order_no_frame_holds_starts_a_new_task(self):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "return",
            "message": "退货 ORD1003",
            "filled_slots": {"order_id": "ORD1002"},
            "pending_slots": ["reason"],
            "task_executed": False,
            "state_stack": [dict(_PARKED)],
        }
        updates = await factory.handle_switch_node(state)

        assert updates["filled_slots"] == {}
        assert updates["pending_slots"] == []
        assert [frame["filled_slots"].get("order_id") for frame in updates["state_stack"]] == [
            "ORD1001",
            "ORD1002",
        ]


# ── handle_switch: what the message states and what the parked frame holds ──


class TestSlotsStatedOnTheRestatedRequest:
    """The message that resumes a parked task can state a slot the task
    already holds: "退货 ORD1001" was staged with one reason and is restated
    with another. The frame replaced all the message stated, after a task of
    another intent as much as after one of its own."""

    @pytest.mark.parametrize(
        ("previous", "open", "executed"),
        [
            ("return", {"order_id": "ORD1002", "reason": "尺寸不合适"}, True),
            ("return", {"order_id": "ORD1002"}, False),
            ("refund", {"order_id": "ORD1002"}, False),
        ],
    )
    async def test_stated_slot_replaces_the_frame_slot(self, previous, open, executed):
        factory = _make_factory()

        state: DialogueState = {
            "intent": "return",
            "prev_intent": previous,
            "message": "退货 ORD1001，原因是尺寸不合适",
            "filled_slots": dict(open),
            "pending_slots": [] if "reason" in open else ["reason"],
            "task_executed": executed,
            "state_stack": [dict(_PARKED)],
        }
        updates = await factory.handle_switch_node(state)

        assert updates["filled_slots"] == {"order_id": "ORD1001", "reason": "尺寸不合适"}
        assert updates["pending_slots"] == []
        assert [frame["intent"] for frame in updates["state_stack"]] == (
            [] if executed else [previous]
        )

    async def test_stated_slot_closes_a_slot_the_frame_still_asked(self):
        factory = _make_factory()
        frame = {**_PARKED, "filled_slots": {"order_id": "ORD1001"}, "pending_slots": ["reason"]}

        state: DialogueState = {
            "intent": "return",
            "prev_intent": "return",
            "message": "退货 ORD1001，因为尺寸不合适",
            "filled_slots": {"order_id": "ORD1002"},
            "pending_slots": ["reason"],
            "task_executed": True,
            "state_stack": [frame],
        }
        updates = await factory.handle_switch_node(state)

        assert updates["filled_slots"] == {"order_id": "ORD1001", "reason": "尺寸不合适"}
        assert updates["pending_slots"] == []


# ── Full graph: a reason stated on the restated write, and a write restated early ──


def _reasons_of_the_write(calls, order_id: str) -> list[tuple[str, str]]:
    return [(called, args["reason"]) for called, args in calls if args.get("order_id") == order_id]


class TestReasonStatedOnTheRestatedWrite:
    @pytest.mark.parametrize(
        ("first", "first_reason", "second", "reason", "word", "restated", "stated", "intent"),
        [
            (
                "退货 ORD1001",
                "损坏",
                "退货 ORD1002",
                "尺寸不合适",
                "确认",
                "退货 ORD1001，原因是不喜欢",
                "不喜欢",
                "return",
            ),
            (
                "退货 ORD1001",
                "损坏",
                "退货 ORD1002",
                "尺寸不合适",
                "确认",
                "退货 ORD1001，因为不喜欢",
                "不喜欢",
                "return",
            ),
            (
                "Refund order ORD1001",
                "it arrived late",
                "Refund order ORD1002",
                "it was damaged",
                "confirm",
                "Refund order ORD1001 because it is the wrong size",
                "it is the wrong size",
                "refund",
            ),
            (
                "退货 ORD1001",
                "损坏",
                "退款 ORD1002",
                None,
                "确认",
                "退货 ORD1001，原因是尺寸不合适",
                "尺寸不合适",
                "return",
            ),
            (
                "Return order ORD1001",
                "damaged",
                "Refund order ORD1002",
                "it arrived late",
                "confirm",
                "Return order ORD1001 because it is the wrong size",
                "it is the wrong size",
                "return",
            ),
        ],
    )
    async def test_stated_reason_is_the_one_staged(
        self, first, first_reason, second, reason, word, restated, stated, intent
    ):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (first, first_reason, second, reason, word):
            if message is not None:
                await invoke(graph, message)

        stated_again = await invoke(graph, restated)

        assert stated_again["pending_confirmation"]["args"] == {
            "order_id": "ORD1001",
            "reason": stated,
        }

        await invoke(graph, word)
        assert _reasons_of_the_write(calls, "ORD1001") == [(intent, stated)]


class TestParkedWriteRestatedWhileAnotherOfItsKindIsOpen:
    @pytest.mark.parametrize(
        ("first", "first_reason", "second", "reason", "word", "intent"),
        [
            ("退货 ORD1001", "损坏", "退货 ORD1002", "尺寸不合适", "确认", "return"),
            (
                "Return order ORD1001",
                "damaged",
                "Return order ORD1002",
                "wrong size",
                "confirm",
                "return",
            ),
        ],
    )
    async def test_restated_request_resumes_the_parked_write(
        self, first, first_reason, second, reason, word, intent
    ):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (first, first_reason, second):
            await invoke(graph, message)

        restated = await invoke(graph, first)

        assert restated["pending_confirmation"]["args"] == {
            "order_id": "ORD1001",
            "reason": first_reason,
        }
        assert [frame["filled_slots"]["order_id"] for frame in restated["state_stack"]] == [
            "ORD1002"
        ]
        assert _writes(calls) == []

        await invoke(graph, word)
        assert _writes(calls) == [(intent, "ORD1001")]

        later = await invoke(graph, word)
        assert later["pending_slots"] == ["reason"]

        for message in (reason, word):
            await invoke(graph, message)
        assert _writes(calls) == [(intent, "ORD1001"), (intent, "ORD1002")]

        after = await invoke(graph, word)

        assert after.get("pending_confirmation") is None
        assert after.get("state_stack") in (None, [])
        assert _writes(calls) == [(intent, "ORD1001"), (intent, "ORD1002")]

    async def test_frame_does_not_outlive_the_request_it_holds(self):
        graph, calls, _, _ = setup_graph(intent_detector=RuleBasedIntentDetector())
        for message in (
            "退货 ORD1001",
            "损坏",
            "退货 ORD1002",
            "退货 ORD1001",
            "确认",
            "确认",
            "尺寸不合适",
            "确认",
            "确认",
        ):
            await invoke(graph, message)

        after = await invoke(graph, "确认")

        assert after.get("pending_confirmation") is None
        assert _writes(calls) == [("return", "ORD1001"), ("return", "ORD1002")]
