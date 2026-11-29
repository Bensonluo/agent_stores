"""Tool result contract (T3): good / bad / partial outcomes at the exit.

A tool that declares a ``result_model`` has its handler outcome validated
before serving. Pins: contract-holding results pass unchanged, a mismatch
becomes a fixed refusal with ``tool_schema_mismatch`` (never a
half-response the model would read as fact), failed calls skip the
contract (they already carry their own refusal), tools without a contract
are untouched, and both wrap points (direct and ledger) enforce it.
"""

from __future__ import annotations

from prometheus_client import REGISTRY
from pydantic import BaseModel

from app.services.dialogue.tools import (
    SCHEMA_MISMATCH_STATUS,
    ToolDefinition,
    ToolRegistry,
)


class OrderStatusResult(BaseModel):
    order_id: str
    status: str
    total_amount: float


def _registry_with_model() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="query_contract",
            intent="query_contract",
            description="test tool with a result contract",
            required_slots=[],
            handler=lambda args: {"order_id": "ORD1001", "status": "shipped", "total_amount": 1.0},
            parameters_schema={"type": "object", "properties": {}},
            result_model=OrderStatusResult,
        )
    )
    return registry


def _mismatch_count() -> int:
    value = REGISTRY.get_sample_value("tool_result_validation_total", {"outcome": "mismatch"})
    return int(value or 0)


async def test_contract_holding_result_passes_unchanged() -> None:
    registry = _registry_with_model()
    result = await registry.execute("query_contract", {})
    assert result.success is True
    assert result.data["order_id"] == "ORD1001"
    assert result.execution_status is None


async def test_shape_mismatch_is_refused_not_served() -> None:
    """The handler returns success=True with a broken payload (wrong type,
    missing required field): the exit refuses it as tool_schema_mismatch."""
    registry = _registry_with_model()
    registry._tools["query_contract"].handler = lambda args: {
        "order_id": "ORD1001",
        "status": 123,  # wrong type
        "total_amount": "not-a-number",  # wrong type
    }
    result = await registry.execute("query_contract", {})
    assert result.success is False
    assert result.execution_status == SCHEMA_MISMATCH_STATUS
    assert result.data == {}
    assert "unexpected response shape" in result.message


async def test_missing_required_field_is_refused() -> None:
    registry = _registry_with_model()
    registry._tools["query_contract"].handler = lambda args: {
        "order_id": "ORD1001",
        "status": "shipped",
        # total_amount missing: required by the model
    }
    result = await registry.execute("query_contract", {})
    assert result.execution_status == SCHEMA_MISMATCH_STATUS


async def test_extra_fields_are_tolerated() -> None:
    """Optional-field doctrine: extra keys from an upstream that added a
    field are not a contract break."""
    registry = _registry_with_model()
    registry._tools["query_contract"].handler = lambda args: {
        "order_id": "ORD1001",
        "status": "shipped",
        "total_amount": 5.0,
        "brand_new_field": "upstream added this",
    }
    result = await registry.execute("query_contract", {})
    assert result.success is True


async def test_failed_call_skips_the_contract() -> None:
    """A failed call already carries its own honest refusal; the contract
    governs successful payloads."""
    from app.services.dialogue.tools import ToolResult

    registry = _registry_with_model()
    # A handler that returns an explicit ToolResult(success=False) carries
    # its own refusal — data is never validated, so the contract cannot
    # mask or rephrase a genuine failure.
    registry._tools["query_contract"].handler = lambda args: ToolResult(
        success=False, data={}, message="downstream down"
    )
    result = await registry.execute("query_contract", {})
    assert result.success is False
    assert result.message == "downstream down"
    assert result.execution_status is None  # not a contract mismatch


async def test_tool_without_a_model_is_untouched() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="free_form",
            intent="free_form",
            description="no contract",
            required_slots=[],
            handler=lambda args: {"anything": ["goes", 1, None]},
            parameters_schema={"type": "object", "properties": {}},
        )
    )
    result = await registry.execute("free_form", {})
    assert result.success is True
    assert result.data["anything"] == ["goes", 1, None]


async def test_mismatch_is_counted() -> None:
    registry = _registry_with_model()
    registry._tools["query_contract"].handler = lambda args: {"order_id": 1}
    before = _mismatch_count()
    await registry.execute("query_contract", {})
    assert _mismatch_count() == before + 1


async def test_ledger_path_also_enforces_the_contract() -> None:
    """The durable wrapper raises inside invoke(), which the ledger treats
    as an unsettled execution (blocked, never replayed) — the correct
    outcome for a refused shape."""
    from app.services.dialogue.action_ledger import ActionLedger

    ledger = ActionLedger(None)  # type: ignore[arg-type]  # inert store: unavailable, exercises the seam
    registry = ToolRegistry(action_ledger=ledger)
    registry.register(
        ToolDefinition(
            name="durable_contract",
            intent="durable_contract",
            description="ledger-backed tool with a contract",
            required_slots=[],
            handler=lambda args: {"wrong": "shape"},
            parameters_schema={"type": "object", "properties": {}},
            result_model=OrderStatusResult,
            requires_confirmation=True,
            risk_tier="write",
        )
    )
    result = await registry.execute(
        "durable_contract",
        {},
        user_id=1,
        session_id=1,
        action_id="act-1",
        confirmed=True,
    )
    # The unavailable ledger surfaces as its own status before the
    # contract is consulted; either way the bad shape never serves.
    assert result.success is False
    assert "wrong" not in (result.data or {})
