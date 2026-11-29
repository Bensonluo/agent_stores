"""Tool risk tiers: declared once, enforced at two layers.

A tool's tier (read / write / financial) decides which tools a session
may be OFFERED (the prompt-level filter) and whether a call may RUN (the
boundary in ``execute``). Two layers on purpose: the filter is an
experience optimisation — the model is not tempted by a write it should
not make — while the boundary is the security edge. A model that
hallucinates a financial tool call must be stopped by the second even
when the first failed or was bypassed.

The boundary's signal is an explicit ``confirmed=True`` from the caller,
NOT the presence of an action id: the action id is a ledger concept, and
a deployment without a ledger still confirms refunds legitimately.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.services.dialogue.tools import (
    DEFAULT_TOOLS,
    RISK_TIERS,
    TIER_FINANCIAL,
    TIER_READ,
    TIER_WRITE,
    ToolDefinition,
    ToolRegistry,
    create_default_tool_registry,
)


def _noop(args: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True}


def _tool(name: str, **kwargs: Any) -> ToolDefinition:
    base: dict[str, Any] = {
        "name": name,
        "intent": name,
        "description": "test tool",
        "required_slots": [],
        "handler": _noop,
        "parameters_schema": {"type": "object", "properties": {}},
    }
    base.update(kwargs)
    return ToolDefinition(**base)


# ---------------------------------------------------------------------------
# Declaration: tier inference and consistency
# ---------------------------------------------------------------------------


class TestTierDeclaration:
    def test_undeclared_tool_is_classified_not_assumed_safe(self) -> None:
        """A tool that predates the field is classified from its
        confirmation flag: requires_confirmation means at least a write."""
        assert _tool("plain").risk_tier == TIER_READ
        assert _tool("gated", requires_confirmation=True).risk_tier == TIER_WRITE

    def test_default_tools_carry_the_expected_tiers(self) -> None:
        tiers = {tool.name: tool.risk_tier for tool in DEFAULT_TOOLS}
        assert tiers["process_refund"] == TIER_FINANCIAL
        assert tiers["process_return"] == TIER_FINANCIAL
        # A complaint creates a durable ticket: a write that moves no money.
        assert tiers["submit_complaint"] == TIER_WRITE
        for name in (
            "query_order_status",
            "track_shipping",
            "get_recent_orders",
            "get_catalog_stats",
        ):
            assert tiers[name] == TIER_READ, name

    def test_financial_tool_must_require_confirmation(self) -> None:
        with pytest.raises(ValueError, match="must require confirmation"):
            _tool("bad", risk_tier=TIER_FINANCIAL, requires_confirmation=False)

    def test_read_tool_cannot_require_confirmation(self) -> None:
        with pytest.raises(ValueError, match="cannot require confirmation"):
            _tool("bad", risk_tier=TIER_READ, requires_confirmation=True)

    def test_unknown_tier_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown risk tier"):
            _tool("bad", risk_tier="catastrophic")

    def test_risk_tiers_constant(self) -> None:
        assert RISK_TIERS == (TIER_READ, TIER_WRITE, TIER_FINANCIAL)


# ---------------------------------------------------------------------------
# Prompt-level filter: which tools a session may be offered
# ---------------------------------------------------------------------------


class TestVisibleTools:
    def test_default_ceiling_shows_everything(self) -> None:
        registry = create_default_tool_registry()
        assert len(registry.visible_tools()) == len(registry.exportable_tools())

    def test_read_only_ceiling_hides_writes_and_financial(self) -> None:
        registry = create_default_tool_registry()
        visible = {tool.name for tool in registry.visible_tools(max_tier=TIER_READ)}
        assert visible == {
            "query_order_status",
            "track_shipping",
            "get_recent_orders",
            "get_catalog_stats",
        }

    def test_write_ceiling_hides_only_financial(self) -> None:
        registry = create_default_tool_registry()
        visible = {tool.name for tool in registry.visible_tools(max_tier=TIER_WRITE)}
        assert "submit_complaint" in visible
        assert "process_refund" not in visible
        assert "process_return" not in visible

    def test_agent_visible_false_keeps_a_tool_out_of_the_prompt(self) -> None:
        registry = ToolRegistry()
        registry.register(_tool("shown"))
        registry.register(_tool("hidden", agent_visible=False))
        assert [t.name for t in registry.visible_tools()] == ["shown"]
        # Still executable through its own path: hiding is not disabling.
        assert registry.get_tool_for_intent("hidden") is not None

    def test_tools_without_a_schema_are_never_offered(self) -> None:
        registry = ToolRegistry()
        registry.register(_tool("no_schema", parameters_schema=None))
        assert registry.visible_tools() == []

    def test_unknown_ceiling_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown risk tier"):
            create_default_tool_registry().visible_tools(max_tier="whatever")


# ---------------------------------------------------------------------------
# Boundary: whether a call may run
# ---------------------------------------------------------------------------


class TestBoundary:
    async def test_financial_tool_refuses_without_confirmed(self) -> None:
        """The core invariant: a financial tool does not run because the
        caller asked. It runs because the caller states the user said yes."""
        registry = create_default_tool_registry()
        result = await registry.execute(
            "refund", {"order_id": "ORD1001", "reason": "质量问题"}, user_id=1
        )
        assert result.success is False
        assert result.execution_status == "confirmation_required"
        assert "moves money" in result.message

    async def test_financial_tool_runs_with_confirmed(self) -> None:
        registry = create_default_tool_registry()
        result = await registry.execute(
            "refund",
            {"order_id": "ORD1001", "reason": "质量问题"},
            user_id=1,
            confirmed=True,
        )
        assert result.success is True
        assert "RF" in result.data["refund_id"]

    async def test_return_is_also_gated(self) -> None:
        registry = create_default_tool_registry()
        refused = await registry.execute(
            "return", {"order_id": "ORD1001", "reason": "x"}, user_id=1
        )
        assert refused.execution_status == "confirmation_required"

    async def test_read_and_write_tools_run_without_the_flag(self) -> None:
        registry = create_default_tool_registry()
        assert (await registry.execute("query_order", {"order_id": "ORD1001"}, user_id=1)).success
        assert (
            await registry.execute("complaint", {"category": "x", "description": "y"}, user_id=1)
        ).success

    async def test_action_id_alone_does_not_authorize_a_financial_tool(self) -> None:
        """An action id is a ledger handle, not a confirmation. Passing one
        without the flag must still be refused."""
        registry = create_default_tool_registry()
        result = await registry.execute(
            "refund",
            {"order_id": "ORD1001", "reason": "质量问题"},
            user_id=1,
            action_id="some-ledger-id",
        )
        assert result.execution_status == "confirmation_required"

    async def test_stand_in_tool_without_the_field_is_classified(self) -> None:
        """A tool object that predates risk_tier is classified from its
        confirmation flag rather than crashing or being trusted."""
        registry = ToolRegistry()

        class LegacyTool:
            name = "legacy_refund"
            intent = "legacy_refund"
            description = "pre-tier tool"
            requires_confirmation = True
            parameters_schema = None
            authorize = None
            calls = 0

            def handler(self, args: dict[str, Any]) -> dict[str, Any]:
                self.calls += 1
                return {"ran": True}

        legacy = LegacyTool()
        registry.register(legacy)  # type: ignore[arg-type]
        # requires_confirmation -> write (not financial): runs, no flag needed.
        assert (await registry.execute("legacy_refund", {})).success
        assert legacy.calls == 1


# ---------------------------------------------------------------------------
# Real compiled graph: the confirmation node supplies the flag
# ---------------------------------------------------------------------------


async def test_confirmed_refund_still_executes_through_the_graph() -> None:
    """The happy path is unchanged: stage, confirm, execute exactly once.
    The node passes confirmed=True; the boundary accepts it."""
    from app.services.evaluation.conversation_farm import build_farm_harness

    chat, registry, _handoff, _llm, _history = build_farm_harness()
    for message in ("我要退款", "ORD1001", "质量问题", "确认"):
        await chat.process_message(1, message, 1)
    executed = [r for r in registry.call_ledger if r.succeeded]
    assert len(executed) == 1 and executed[0].tool == "process_refund"


async def test_agent_cannot_execute_a_refund_it_was_not_authorized_for() -> None:
    """The agent loop's tool call for a financial tool is staged, never
    run: it reaches the registry without confirmed=True and is refused."""
    from app.services.evaluation.conversation_farm import build_farm_harness

    chat, registry, _handoff, _llm, _history = build_farm_harness()
    # A bare refund request never says the confirm word.
    await chat.process_message(1, "我要退款 ORD1001 原因是质量问题 直接退了", 1)
    executed = [r for r in registry.call_ledger if r.succeeded]
    assert executed == []
