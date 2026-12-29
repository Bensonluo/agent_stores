"""Run all three extended shopping suites locally. Requires explicit --live for models."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PIPELINE = ROOT.parent / "evaluation_pipeline"
SUITES = ("category", "dialogue", "transaction")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="New directory for trial files and reports")
    cli.add_argument("--pipeline", type=Path, default=DEFAULT_PIPELINE)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    args = cli.parse_args()
    pipeline = args.pipeline.resolve()
    interpreter = pipeline / ".venv/bin/python"
    if not interpreter.is_file():
        cli.error("Could not locate evaluation_pipeline's Python interpreter")
    out = args.output.resolve()
    if out.exists():
        cli.error("Choose a new output directory to keep earlier recordings intact")
    out.mkdir(parents=True)
    summary = {}
    for name in SUITES:
        path = out / (name + ".json")
        cmd = [
            sys.executable,
            "-m",
            "app.tests.e2e." + name + "_eval",
            str(path),
            "--repeat",
            str(args.repeat),
        ]
        if args.live:
            cmd.append("--live")
        if subprocess.run(cmd, cwd=ROOT).returncode:
            summary[name] = {"passed": False, "error": "collection"}
            continue
        result = subprocess.run(
            [
                str(interpreter),
                "app/tests/e2e/score_shopping.py",
                str(path),
                "--pipeline",
                str(pipeline),
            ],
            cwd=ROOT,
        )
        report = path.with_suffix(".report.json")
        if not report.is_file():
            summary[name] = {"passed": False, "error": "scoring"}
            continue
        data = json.loads(report.read_text())
        summary[name] = {
            "passed": result.returncode == 0 and data["gate"]["passed"],
            "live": data["live"],
            "trials": len(data["trials"]["records"]),
            "completion": data["scores"]["task_completion_rate"],
            "failed_checks": data["failed_checks"],
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0 if all(s["passed"] for s in summary.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
