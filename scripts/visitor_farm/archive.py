"""Write-once local run folders. Save inputs before the first service call."""

import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .cases import Journey

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = ROOT / "logs" / "conversation-farm"
Row = dict[str, Any]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def write_json(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, timeout=4, text=True
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


class RunArchive:
    def __init__(
        self,
        mode: str,
        inputs: list[Row],
        *,
        source: Path | None = None,
        imported: bool = False,
        workers: int | None = None,
    ) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        self.path = ARCHIVE_ROOT / f"{stamp}-{mode}-{uuid4().hex[:8]}"
        self.path.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.manifest: Row = {
            "format": 1,
            "mode": mode,
            "run": self.path.name,
            "created_utc": now(),
            "source_run": source.name if source else None,
            "imported": imported,
            "code_at_archive": _git("rev-parse", "HEAD"),
            "workspace_modified": bool(_git("status", "--porcelain")),
            "planned": len(inputs),
            "state": "started",
            "workers": workers,
        }
        write_json(self.path / "cases.json", inputs)
        write_json(self.path / "manifest.json", self.manifest)
        for name in ("events.jsonl", "results.jsonl"):
            (self.path / name).touch(mode=0o600, exist_ok=False)
        print(f"Farm archive: {self.path}", flush=True)

    @classmethod
    def visitor(
        cls,
        cases: Sequence[Journey],
        source: Path | None = None,
        *,
        imported: bool = False,
        workers: int = 2,
    ) -> "RunArchive":
        return cls(
            "visitor",
            [c.model_dump(exclude_defaults=True) for c in cases],
            source=source,
            imported=imported,
            workers=workers,
        )

    def append(self, name: str, row: Row) -> None:
        # Close after every write, including during long running multi-turn cases.
        with (self.path / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def event(self, entry: Row) -> None:
        self.append("events.jsonl", {"saved_utc": now(), **entry})

    def result(self, row: Row) -> None:
        self.append("results.jsonl", row)

    def finish(self, report: Row, *, previous: dict[str, str] | None = None) -> None:
        report["run"] = self.path.name
        if previous:
            for row in report["results"]:
                if row["id"] in previous:
                    row["before"] = previous[row["id"]]
        write_json(self.path / "report.json", report)
        if report.get("mode") == "visitor":
            from .report import html_report

            (self.path / "index.html").write_text(html_report(report), encoding="utf-8")
        self.manifest.update(
            finished_utc=now(),
            completed=len(report["results"]),
            state="partial" if report.get("not_run") else "finished",
        )
        write_json(self.path / "manifest.json", self.manifest)
