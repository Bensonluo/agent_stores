"""Exercise the visitor CLI's archive, offline review, and fresh replay entirely in tmp_path."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

import scripts.run_conversation_farm as cli
import scripts.visitor_farm.archive as archive
from scripts.visitor_farm import run
from scripts.visitor_farm.transport import Pace

QUESTION = "退货时该带什么？"
ANSWER = "请保留商品和配件。\n有包装也请保留。"
FOLLOWUP = "运费由谁承担？"
PURCHASE = "p_" + "c" * 32
FILES = {
    "cases.json",
    "results.jsonl",
    "report.json",
    "index.html",
    "events.jsonl",
    "manifest.json",
}


def case(name: str, *questions: str) -> dict[str, Any]:
    return {
        "id": name,
        "goal": "咨询售后",
        "category": "after_sales",
        "turns": [{"say": q, "checks": ["no_trade", "chinese"]} for q in questions],
    }


class Trial:
    def __init__(self, patch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.patch = patch
        self.corpus = tmp_path / "fixture.json"
        self.sessions = 0
        self.questions: list[str] = []
        self.reply = ANSWER
        self.offline = False

    def respond(self, request: httpx.Request) -> httpx.Response:
        if self.offline:
            pytest.fail("Offline grading must not create a visitor or check readiness")
        if request.url.path == "/ready":
            return httpx.Response(200, json={"status": "ready", "chat": "initialized"})
        if request.url.path.endswith("/bootstrap"):
            assert "cookie" not in request.headers
            self.sessions += 1
            session = {"id": self.sessions, "session_key": f"fixture-key-{self.sessions}"}
            return httpx.Response(
                200,
                json={"session": session},
                headers={"set-cookie": f"visitor=fixture-cookie-{self.sessions}; Path=/"},
            )
        assert request.url.path.endswith("/chat/stream")
        data = json.loads(request.content)
        number = data["session_id"]
        assert data["expected_session_key"] == f"fixture-key-{number}"
        assert request.headers["cookie"] == f"visitor=fixture-cookie-{number}"
        self.questions.append(data["message"])
        if data["message"] == FOLLOWUP:
            return httpx.Response(503, text="fixture-unavailable-detail")
        receipt = {
            "session_id": number,
            "session_key": data["expected_session_key"],
            "status": "completed",
            "message_id": 918273,
            "ui": {"mode": "mock", "purchase_id": PURCHASE, "version": 1, "stage": "shopping"},
            "recent_orders": [{"purchase_id": PURCHASE, "order_id": "fixture-order-id"}],
        }
        text = "".join(f"data: {line}\n" for line in self.reply.splitlines())
        text += f"\nevent: completion\ndata: {json.dumps(receipt)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})

    async def call(self, *args: str) -> int:
        self.patch.setattr(sys, "argv", ["run_conversation_farm.py", "--mode", "visitor", *args])
        return await cli.main()

    async def start(self, *cases: dict[str, Any], expected: int = 0, pause: bool = False) -> Path:
        self.corpus.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
        extra = ["--stop-after-errors", "1"] if pause else []
        assert await self.call("--cases", str(self.corpus), "--limit", "0", *extra) == expected
        (saved,) = archive.ARCHIVE_ROOT.glob("*/report.json")
        return saved.parent


@pytest.fixture
def trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Trial:
    guest = Trial(monkeypatch, tmp_path)
    client = httpx.AsyncClient

    def mock_client(**kwargs: Any) -> httpx.AsyncClient:
        return client(transport=httpx.MockTransport(guest.respond), **kwargs)

    async def no_wait(_pace: Pace) -> None:
        pass

    lock = tmp_path / "isolated.lock"
    lock.touch()
    monkeypatch.setattr(run, "_LOCK_TARGET", lock)
    monkeypatch.setattr(archive, "ARCHIVE_ROOT", tmp_path / "runs")
    monkeypatch.setattr(archive, "_git", lambda *_args: "fixture-revision")
    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    monkeypatch.setattr(Pace, "wait", no_wait)
    return guest


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_cancelled_run_finalizes_partial_evidence(trial: Trial) -> None:
    async def interrupt(*_args: Any) -> list[dict[str, Any]]:
        raise asyncio.CancelledError

    trial.patch.setattr(run, "collect", interrupt)
    skipped = await trial.start(case("cancelled", QUESTION), expected=130)
    report = read(skipped / "report.json")
    assert report["not_run"] == ["cancelled"] and report["scenarios"] == 0
    manifest = read(skipped / "manifest.json")
    assert manifest["state"] == "partial" and manifest["completed"] == 0
    assert (skipped / "index.html").exists()


async def test_readiness_failure_is_not_a_failed_journey(trial: Trial) -> None:
    def unavailable(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/ready"
        return httpx.Response(503, text="fixture-unavailable-detail")

    trial.patch.setattr(trial, "respond", unavailable)
    path = await trial.start(case("first", QUESTION), case("second", QUESTION), expected=2)
    report = read(path / "report.json")
    assert report["run_error"] == {"stage": "ready", "kind": "transport", "code": "http_503"}
    assert report["error"] == report["failed"] == report["scenarios"] == 0
    assert report["planned"] == 2 and report["not_run"] == ["first", "second"]
    assert report["evidence_sources"] == {} and trial.sessions == 0
    page = (path / "index.html").read_text()
    assert "就绪检查失败" in page and "fixture-unavailable-detail" not in page
    assert "未取得记录 2" in page and "0.0%" not in page


async def test_evidence_retains_conversation_and_distinguishes_unfinished_turns(
    trial: Trial,
) -> None:
    saved = await trial.start(case("partial", QUESTION, FOLLOWUP), expected=1)
    assert {p.name for p in saved.iterdir() if p.is_file()} >= FILES
    assert read(saved / "manifest.json")["planned"] == 1
    events = lines(saved / "events.jsonl")
    assert [(e["step"], e["event"]) for e in events] == [
        (1, "planned"),
        (1, "sent"),
        (1, "reply"),
        (2, "planned"),
        (2, "sent"),
        (2, "stopped"),
    ]
    assert [e["say"] for e in events if e["event"] == "sent"] == [QUESTION, FOLLOWUP]
    assert events[2]["response"]["answer"] == ANSWER
    assert events[-1]["reason"] == "http_503"
    (snapshot,) = read(saved / "cases.json")
    assert [t["say"] for t in snapshot["turns"]] == [QUESTION, FOLLOWUP]
    (raw,) = lines(saved / "results.jsonl")
    assert raw["turns"][0]["answer"] == ANSWER and raw["error"] == "http_503"
    report = read(saved / "report.json")
    assert report["run_kind"] == "fresh" and report["errors_by_kind"] == {"transport": 1}
    manifest = read(saved / "manifest.json")
    for key in ("run_kind", "suite_version", "grader_version", "evidence_sources"):
        assert manifest[key] == report[key]
    assert report["completed_steps"] == 1 and report["expected_steps"] == 2
    (result,) = report["results"]
    assert result["next_step"] == FOLLOWUP and result["status"] == "error"
    (turn,) = result["turns"]
    assert (turn["say"], turn["answer"]) == (QUESTION, ANSWER)
    page = (saved / "index.html").read_text(encoding="utf-8")
    assert QUESTION in page and ANSWER.splitlines()[0] in page
    for name in FILES:
        content = (saved / name).read_text(encoding="utf-8")
        for field in (
            "session_key",
            "session_id",
            "message_id",
            "purchase_id",
            "order_id",
            "fixture-cookie-",
            "fixture-key-",
            "fixture-order-id",
            PURCHASE,
            "fixture-unavailable-detail",
        ):
            assert field not in content, (name, field)


async def test_regrade_is_offline_and_replay_uses_snapshot_with_a_new_guest(trial: Trial) -> None:
    original = await trial.start(case("chosen", QUESTION), case("other", "购物前能先询问吗？"))
    source = {name: (original / name).read_bytes() for name in FILES}
    trial.corpus.write_text("[]", encoding="utf-8")
    select = ["--from-run", str(original), "--scenario", "chosen"]
    trial.offline = True
    assert await trial.call(*select, "--regrade") == 0
    assert trial.sessions == 2 and len(trial.questions) == 2
    assert all((original / name).read_bytes() == data for name, data in source.items())
    prior = set(archive.ARCHIVE_ROOT.glob("*/report.json"))
    assert prior == {original / "report.json"}
    trial.offline = False
    trial.reply = "本次重新回答。"
    assert await trial.call(*select) == 0
    assert trial.sessions == 3 and trial.questions[2:] == [QUESTION]
    (new,) = set(archive.ARCHIVE_ROOT.glob("*/report.json")) - prior
    assert read(new.parent / "manifest.json")["source_run"] == original.name
    assert read(new)["run_kind"] == "fresh_replay"
    assert read(new)["evidence_sources"] == {"fresh": 1}
    (replayed,) = read(new)["results"]
    assert replayed["before"] == "passed"
    assert replayed["id"] == "chosen" and replayed["turns"][0]["answer"] == trial.reply
    assert all((original / name).read_bytes() == data for name, data in source.items())


async def test_paused_run_keeps_the_unstarted_scenarios_in_its_snapshot(trial: Trial) -> None:
    saved = await trial.start(
        *(case(f"pause-{i}", FOLLOWUP) for i in range(5)), expected=1, pause=True
    )
    planned = {row["id"] for row in read(saved / "cases.json")}
    observed = {row["id"] for row in lines(saved / "results.jsonl")}
    report = read(saved / "report.json")
    assert len(planned) == 5 and 0 < len(observed) < len(planned)
    assert read(saved / "manifest.json")["state"] == "partial"
    assert set(report["not_run"]) == planned - observed
    assert report["error"] == report["scenarios"] == len(observed)


async def test_offline_export_cannot_overwrite_the_original_report(
    trial: Trial, tmp_path: Path
) -> None:
    saved = await trial.start(case("chosen", QUESTION), case("other", "支持售后吗？"))
    original = saved / "report.json"
    before = original.read_bytes()
    trial.offline = True
    select = ["--from-run", str(saved), "--scenario", "chosen", "--regrade", "--json"]
    assert await trial.call(*select, str(original)) == 2
    assert original.read_bytes() == before
    export = tmp_path / "regraded.json"
    assert await trial.call(*select, str(export)) == 0
    assert read(export)["run_kind"] == "offline_regrade"
    assert read(export)["evidence_sources"] == {"archive": 1}
    assert read(export)["comparison"]["matched"] == 1
    (chosen,) = read(export)["results"]
    assert chosen["before"] == "passed"
    assert chosen["id"] == "chosen" and chosen["turns"][0]["answer"] == ANSWER


async def test_prior_status_uses_frozen_verdict_and_only_replays_requested_cases(
    trial: Trial,
) -> None:
    failed = case("missing", QUESTION)
    review = case("unclear", QUESTION)
    failed["turns"][0]["checks"].append("citations")
    review["turns"][0]["any"] = ["明确"]
    saved = await trial.start(case("okay", QUESTION), failed, review)
    source = {name: (saved / name).read_bytes() for name in FILES}
    trial.reply = "明确答复。"
    args = ["--prior-status", "failed", "--prior-status", "review"]
    assert await trial.call(*args) == 2
    assert await trial.call("--from-run", str(saved), *args) == 0
    (new,) = set(archive.ARCHIVE_ROOT.glob("*/report.json")) - {saved / "report.json"}
    assert [(r["id"], r["before"], r["status"]) for r in read(new)["results"]] == [
        ("missing", "failed", "failed"),
        ("unclear", "review", "passed"),
    ]
    assert trial.sessions == 5
    assert all((saved / name).read_bytes() == data for name, data in source.items())


async def test_resume_from_archive_writes_only_to_child(trial: Trial) -> None:
    saved = await trial.start(
        *(case(f"start-{i}", FOLLOWUP) for i in range(5)), expected=1, pause=True
    )
    source = {name: (saved / name).read_bytes() for name in FILES}
    assert await trial.call("--from-run", str(saved), "--resume", "--limit", "0") == 1
    (new,) = set(archive.ARCHIVE_ROOT.glob("*/report.json")) - {saved / "report.json"}
    assert trial.sessions == 5
    assert len(read(new)["results"]) == 5
    prior_count = read(saved / "report.json")["scenarios"]
    assert read(new)["run_kind"] == "resume"
    assert read(new)["evidence_sources"] == {"checkpoint": prior_count, "fresh": 5 - prior_count}
    assert read(new)["comparison"]["matched"] == prior_count
    assert all((saved / name).read_bytes() == data for name, data in source.items())


async def test_partial_answer_is_saved_but_not_marked_complete(
    trial: Trial, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = trial.respond

    def interrupted(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/chat/stream"):
            return original(request)
        wire = "data: 已收到一段回复。\n\ndata: [STREAM_ERROR]\n\n"
        return httpx.Response(200, text=wire, headers={"content-type": "text/event-stream"})

    monkeypatch.setattr(trial, "respond", interrupted)
    saved = await trial.start(case("incomplete", QUESTION), expected=1)
    (row,) = lines(saved / "results.jsonl")
    assert not row["turns"]
    assert row["error"] == "STREAM_ERROR"
    assert row["partial_response"]["answer"] == "已收到一段回复。"
    assert row["partial_response"]["confirmed"] is False
    assert lines(saved / "events.jsonl")[-1]["partial_response"] == row["partial_response"]
    report = read(saved / "report.json")
    assert report["completed_steps"] == 0 and report["error"] == 1
    assert "未确认，不能作为完成记录" in (saved / "index.html").read_text(encoding="utf-8")


async def test_transport_disconnect_records_only_complete_partial_frames(
    trial: Trial, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = trial.respond

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield "data: 正在回复。\n\ndata: unfinished".encode()
            raise httpx.ReadError("connection lost")

    def disconnected(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/chat/stream"):
            return original(request)
        return httpx.Response(
            200, stream=BrokenStream(), headers={"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(trial, "respond", disconnected)
    saved = await trial.start(case("truncated", QUESTION), expected=1)
    (row,) = lines(saved / "results.jsonl")
    assert row["error"] == "ReadError" and row["turns"] == []
    assert row["partial_response"]["answer"] == "正在回复。"
    assert "unfinished" not in (saved / "results.jsonl").read_text()
