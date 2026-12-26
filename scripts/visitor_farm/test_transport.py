"""Offline checks of the guest API contract and resumable journey execution."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from . import run
from .cases import Action, Journey, Turn, signature
from .transport import BASE, Blocked, Interrupted, Pace, Row, controls, decode, play

SCOPE = {"session_id": 7, "expected_session_key": "mock-session-key"}
PURCHASE = "p_" + "a" * 32
DONE = "data: [DONE]\n\n"


def receipt(**overrides: Any) -> Row:
    return {
        "session_id": 7,
        "session_key": SCOPE["expected_session_key"],
        "message_id": 99,
        "status": "completed",
        **overrides,
    }


def event(kind: str, **data: Any) -> str:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


def turn(action: Action | None = None) -> Turn:
    return Turn(action=action, say=action or "查询", checks=["no_trade"])


def journey(name: str, *actions: Action) -> Journey:
    return Journey(id=name, category="demo", goal="查询", turns=[turn(), *map(turn, actions)])


def test_stream_preserves_whitespace_and_collects_metadata_around_the_receipt() -> None:
    wire = (
        ": heartbeat\n\ndata: 第一行\ndata:  第二行\ndata: \n\n"
        "data: \ndata: \n\ndata:第三行\n\n"
        + event("citations", citations=[{}, {}])
        + event("completion", **receipt())
        + event("trace", stage="cs.pipeline", status="end", detail={"route": "shopping"})
        + DONE
    )
    answer, completion, count, trace = decode(wire.replace("\n", "\r\n"), SCOPE)
    assert answer == "第一行\n 第二行\n\n第三行"
    assert completion == receipt()
    assert count == 2 and trace["route"] == "shopping"


@pytest.mark.parametrize(
    ("tail", "reason"),
    [
        (DONE, "invalid_receipt"),
        (event("completion", **receipt()), "incomplete_stream"),
        (event("completion", **receipt(status="failed")) + DONE, "invalid_receipt"),
        (event("completion", **receipt(session_id=8)) + DONE, "invalid_receipt"),
        (event("completion", **receipt(session_key="old")) + DONE, "invalid_receipt"),
        (event("completion", **receipt(message_id=None)) + DONE, "invalid_receipt"),
        (event("completion", **receipt()) * 2 + DONE, "receipt_order"),
        (event("completion", **receipt()) + "data: late\n\n" + DONE, "answer_after_receipt"),
        ("data: [STREAM_ERROR]\n\n", "STREAM_ERROR"),
        ("data: [CONVERSATION_BUSY]\n\n", "CONVERSATION_BUSY"),
    ],
)
def test_unconfirmed_stream_is_not_a_success(tail: str, reason: str) -> None:
    with pytest.raises(Interrupted, match=reason):
        decode("data: text\n\n" + tail, SCOPE)


def view(stage: str, **extra: Any) -> Row:
    return {"purchase_id": PURCHASE, "version": 3, "stage": stage, "mode": "mock", **extra}


@pytest.mark.parametrize(
    ("stage", "expected", "click", "wrong"),
    [
        ("quoted", "confirm_order", "order", "pay"),
        ("awaiting_payment", "confirm_payment", "pay", "order"),
    ],
)
def test_approval_uses_only_the_matching_card_fields(
    stage: str, expected: str, click: Action, wrong: Action
) -> None:
    fields = {
        "action": expected,
        "purchase_id": PURCHASE,
        "purchase_version": 3,
        "generation": 2,
        "quote_hash": "mock-quote",
        "currency": "CNY",
        "total_minor": 200,
    }
    prior = receipt(
        ui=view(stage, approval={**fields, "stage": stage, "lines": [{"name": "Demo"}]})
    )
    assert controls(turn(click), prior, PURCHASE) == {"approval_action": fields}
    with pytest.raises(Blocked):
        controls(turn(wrong), prior, PURCHASE)
    with pytest.raises(Blocked):
        controls(turn(click), prior, "another")


def test_shopping_controls_bind_card_version_selected_items_and_available_plan() -> None:
    products = [
        {"sku_id": "none", "available_quantity": 0},
        {"sku_id": "first", "available_quantity": 1},
        {"sku_id": "second", "available_quantity": 2},
    ]
    option = {"lines": [{"orderable": True, "sku_id": "first"}], "within_budget": True}
    ui = view(
        "shopping",
        blocks=[{"type": "catalog", "items": products}],
        bundles=[{**option, "within_budget": False}, {**option, "missing": ["x"]}, option],
    )
    prior = receipt(ui=ui)
    base = {"purchase_id": PURCHASE, "version": 3, "message_id": prior["message_id"]}
    assert controls(turn("compare"), prior, PURCHASE)["shopping_action"] == {
        **base,
        "action": "compare_items",
        "sku_ids": ["first", "second"],
    }
    assert controls(turn("preview"), prior, PURCHASE)["shopping_action"] == {
        **base,
        "action": "preview_single",
        "sku_id": "first",
        "quantity": 1,
    }
    assert controls(turn("add"), prior, PURCHASE)["shopping_action"] == {
        **base,
        "action": "add_bundle",
        "bundle_index": 2,
    }
    ui["bundles_stale"] = True
    with pytest.raises(Blocked):
        controls(turn("add"), prior, PURCHASE)


@pytest.mark.parametrize(
    "prior",
    [
        view("cart", blocks=[{"type": "cart", "cart": {"lines": []}}]),
        view("quoted", approval={"action": "confirm_order"}),
        view("quoted", blocks=[{"type": "status", "blocked_approval_reason": "policy_unverified"}]),
        view("paid"),
    ],
)
def test_checkout_stops_when_the_card_has_no_checkout_control(prior: Row) -> None:
    with pytest.raises(Blocked):
        controls(turn("checkout"), receipt(ui=prior), PURCHASE)


def test_checkout_requests_current_version_for_a_recoverable_cart_or_quote() -> None:
    cart = view("cart", blocks=[{"type": "cart", "cart": {"lines": [{"sku_id": "one"}]}}])
    for ui in (cart, view("quoted")):
        assert controls(turn("checkout"), receipt(ui=ui), PURCHASE) == {
            "order_action": {
                "action": "refresh_quote",
                "purchase_id": PURCHASE,
                "purchase_version": 3,
            }
        }


@pytest.mark.parametrize(
    ("plan", "ui"),
    [
        ({"cart_preview": {"remaining_minor": -1, "orderable": True}}, {}),
        ({"cart_preview": {"scope": "unknown", "after_minor": 900}, "budget_minor": 800}, {}),
        ({}, {"policy_checks": [{"sku_id": "one", "status": "unknown"}]}),
        (
            {},
            {
                "blocks": [
                    {"type": "catalog", "items": [{"sku_id": "one", "requirement_conflicts": [{}]}]}
                ]
            },
        ),
    ],
)
def test_does_not_add_a_bundle_without_clear_budget_or_eligibility(plan: Row, ui: Row) -> None:
    bundle = {"total_minor": 700, "lines": [{"orderable": True, "sku_id": "one"}], **plan}
    with pytest.raises(Blocked):
        controls(turn("add"), receipt(ui=view("shopping", bundles=[bundle], **ui)), PURCHASE)


@pytest.mark.parametrize("stage", ["awaiting_payment", "refunded", "quoted"])
def test_unpaid_or_already_refunded_purchase_has_no_refund_action(stage: str) -> None:
    prior = receipt(ui=view(stage))
    with pytest.raises(Blocked):
        controls(turn("refund"), prior, PURCHASE)
    assert (
        controls(turn("policy"), prior, PURCHASE)["order_action"]["action"] == "view_return_policy"
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def no_wait(self: Pace) -> None:
        pass

    def no_network(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Unexpected network access")

    lock = tmp_path / "farm.lock"
    lock.touch()
    monkeypatch.setattr(run, "_LOCK_TARGET", lock)
    monkeypatch.setattr(Pace, "wait", no_wait)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_network)


def bootstrap() -> httpx.Response:
    return httpx.Response(
        200,
        json={"session": {"id": 7, "session_key": SCOPE["expected_session_key"]}},
        headers={"set-cookie": "guest=mock-cookie; Path=/"},
    )


def reply(ui: Row | None = None, answer: str = "完成") -> httpx.Response:
    wire = f"data: {answer}\n\n" + event("completion", **receipt(ui=ui)) + DONE
    return httpx.Response(200, text=wire, headers={"content-type": "text/event-stream"})


async def test_status_refresh_replaces_card_but_history_verifies_last_chat_receipt() -> None:
    def respond(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/bootstrap"):
            return bootstrap()
        if req.url.path.endswith("/history"):
            return httpx.Response(200, json=receipt(messages=[receipt()]))
        if req.url.path.endswith(f"/purchases/{PURCHASE}"):
            return httpx.Response(200, json=receipt(ui=view("paid")))
        data = json.loads(req.content)
        if data["message"] == "查询":
            return reply(view("awaiting_payment"))
        assert data["order_action"] == {"action": "request_full_refund", "purchase_id": PURCHASE}
        return reply(view("paid"), "请核对")

    async with httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(respond)) as client:
        row = await play(client, journey("readback", "status", "history", "refund"), Pace())
    assert [x["answer"] for x in row["turns"]] == ["完成", "status", "history", "请核对"]


@pytest.mark.parametrize(
    ("failure", "result"),
    [
        ("history", {"blocked": "reply_not_persisted"}),
        ("status", {"blocked": "wrong_purchase"}),
        ("scope", {"error": "readback_scope"}),
        ("error", {"error": "http_503"}),
        ("timeout", {"error": "ReadTimeout"}),
    ],
)
async def test_readback_failure_stops_later_clicks(failure: str, result: Row) -> None:
    calls = []

    def respond(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path.endswith("/bootstrap"):
            return bootstrap()
        if req.url.path.endswith("/chat/stream"):
            return reply(view("paid"))
        assert (
            req.method == "GET"
            and req.url.params["expected_session_key"] == SCOPE["expected_session_key"]
        )
        if failure == "error":
            return httpx.Response(503, text="mock-cookie")
        if failure == "timeout":
            raise httpx.ReadTimeout("mock-cookie")
        return httpx.Response(
            200,
            json=receipt(
                session_id=8 if failure == "scope" else 7,
                messages=[receipt(message_id=13)],
                ui=view("paid", purchase_id="other"),
            ),
        )

    case = journey("readback", "history" if failure == "history" else "status", "refund")
    async with httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(respond)) as client:
        row = await play(client, case, Pace())
    assert len(calls) == 3 and len(row["turns"]) == 1
    assert result.items() <= row.items()
    assert "mock-cookie" not in json.dumps(row)


async def test_resume_isolated_clients_redacted_checkpoint_and_input_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    starts: list[httpx.Request] = []
    ready = 0
    original = httpx.AsyncClient

    def respond(req: httpx.Request) -> httpx.Response:
        nonlocal ready
        if req.url.path == "/ready":
            ready += 1
            return httpx.Response(200, json={"status": "ready", "chat": "initialized"})
        if req.url.path.endswith("/bootstrap"):
            assert "cookie" not in req.headers
            starts.append(req)
            return bootstrap()
        assert req.headers["cookie"] == "guest=mock-cookie"
        if req.url.path.endswith("/history"):
            return httpx.Response(200, json=receipt(messages=[receipt()]))
        assert req.url.path.endswith("/chat/stream")
        data = json.loads(req.content)
        assert data["include_completion"] and data["include_citations"]
        assert SCOPE.items() <= data.items()
        return reply(view("paid", approval={"quote_hash": "mock-quote"}), f"订单{PURCHASE}已支付")

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        return original(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    checkpoint = tmp_path / "progress.jsonl"
    cases = [journey("first", "history"), journey("second"), journey("third")]
    await run.collect(cases[1:2], checkpoint=checkpoint)
    rows = await run.collect(cases, workers=2, checkpoint=checkpoint, resume=True)
    assert [row["id"] for row in rows] == [case.id for case in cases]
    assert rows[0]["turns"][-1]["read"] == "history"
    assert all("error" not in row and "blocked" not in row for row in rows)
    assert await run.collect(cases, checkpoint=checkpoint, resume=True) == rows
    with pytest.raises(ValueError, match="Changed inputs"):
        await run.collect([journey("first")], checkpoint=checkpoint, resume=True)
    assert len(starts) == 3 and ready == 2
    stored = checkpoint.read_text(encoding="utf-8")
    assert len(stored.splitlines()) == 3
    for private in (
        "mock-session-key",
        "mock-cookie",
        "mock-quote",
        PURCHASE,
        "message_id",
        "session_id",
    ):
        assert private not in stored


async def test_duplicate_inputs_and_duplicate_checkpoint_rows_fail_before_network(
    tmp_path: Path,
) -> None:
    case = journey("one")
    with pytest.raises(ValueError, match="Duplicate"):
        await run.collect([case, case])
    checkpoint = tmp_path / "duplicate.jsonl"
    checkpoint.write_text((json.dumps({"id": case.id, "input": signature(case)}) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        await run.collect([case], checkpoint=checkpoint, resume=True)


@pytest.mark.parametrize("invalid", [0, 1, 3, 4])
async def test_worker_count_is_fixed(invalid: int) -> None:
    with pytest.raises(ValueError, match="Invalid visitor"):
        await run.collect([journey("invalid")], workers=invalid)


async def test_two_workers_share_one_pace_and_pause_after_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    real = httpx.AsyncClient

    def fake_client(**kwargs: Any) -> httpx.AsyncClient:
        return real(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"status": "ready", "chat": "initialized"})
            ),
            **kwargs,
        )

    active = 0
    peak = 0
    budgets = set()

    async def failing_play(_client: httpx.AsyncClient, case: Journey, pace: Pace) -> Row:
        nonlocal active, peak
        budgets.add(pace)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return {"id": case.id, "turns": [], "error": "TimeoutError"}

    monkeypatch.setattr(httpx, "AsyncClient", fake_client)
    monkeypatch.setattr(run, "play", failing_play)
    cases = [journey(f"pause-{i}") for i in range(7)]
    path = tmp_path / "partial.jsonl"
    rows = await run.collect(cases, checkpoint=path, stop_after_errors=2)
    assert peak == 2 and len(budgets) == 1 and 2 <= len(rows) <= 3
    import time

    (shared_pace,) = budgets
    assert shared_pace.next_start >= time.monotonic() + 29
    assert len(run.read_checkpoint(path)) == len(rows)
    completed = await run.collect(cases, checkpoint=path, resume=True)
    assert len(completed) == len(cases)


async def test_throttle_delays_both_workers() -> None:
    import time

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("bootstrap"):
            return bootstrap()
        return httpx.Response(429, headers={"Retry-After": "47"})

    pace = Pace()
    start = time.monotonic()
    async with httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(respond)) as client:
        row = await play(client, journey("limited"), pace)
    assert row["error"] == "http_429" and start + 47 <= pace.next_start <= time.monotonic() + 47


def test_stream_keeps_routing_source_without_copying_private_reasons() -> None:
    wire = (
        event(
            "trace",
            stage="cs.intent",
            status="detail",
            detail={"intent": "shopping", "router": "rule_fallback", "reason": "private"},
        )
        + "data: ok\n\n"
        + event("completion", **receipt())
        + DONE
    )
    assert decode(wire, SCOPE)[-1] == {"route": "shopping", "router": "rule_fallback"}
