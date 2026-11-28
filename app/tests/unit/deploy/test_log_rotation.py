"""Log rotation contract for the two application containers.

The ``json-file`` driver never rotates unless told to: its default is one
unlimited file, so a verbose container grows until the disk does. The api
container is verbose whenever ``DEBUG=true`` (the SQL echo is on then),
which is why it needs an explicit ceiling.

The bound is by size, not by age. The driver has no age option, so the
ceiling is sized for roughly a month of output at the measured idle rate
(about 150 MB a day). Rotated files are gzipped, which keeps that month
under 1 GB on disk. These tests pin the guard so a future compose edit
cannot silently drop it, shrink it or lift it without looking.
"""

import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[4]
_COMPOSE_PATH = _REPO_ROOT / "docker-compose.yml"
_ROTATED_SERVICES = ("api", "commerce-provider")

# Raw history the ceiling must keep: at least ~1 GB (a few days), at most 5 GB (~a month).
_MIN_RAW_MB = 1024
_MAX_RAW_MB = 5120
_UNIT_MB = {"k": 1 / 1024, "m": 1, "g": 1024}


def _logging(service: str) -> tuple[Any, dict[str, Any]]:
    compose = yaml.safe_load(_COMPOSE_PATH.read_text())
    services = cast("dict[str, Any]", compose["services"])
    logging_config = cast("dict[str, Any]", services[service]["logging"])
    return logging_config["driver"], cast("dict[str, Any]", logging_config["options"])


def _to_mb(size: str) -> float:
    """Parse a compose / docker size string ("100m", "2g") to MB."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kKmMgG])[bB]?", size.strip())
    if not match:
        raise AssertionError(f"Unparseable size string: {size!r}")
    value, unit = match.groups()
    return float(value) * _UNIT_MB[unit.lower()]


class TestLogRotation:
    @pytest.mark.parametrize("service", _ROTATED_SERVICES)
    def test_application_containers_rotate_json_file_logs(self, service: str) -> None:
        driver, options = _logging(service)

        assert driver == "json-file", f"{service} must keep the json-file driver"
        assert {"max-size", "max-file", "compress"} <= set(options), service

    @pytest.mark.parametrize("service", _ROTATED_SERVICES)
    def test_retention_is_bounded_and_compressed(self, service: str) -> None:
        _, options = _logging(service)

        files = int(options["max-file"])
        raw_mb = _to_mb(str(options["max-size"])) * files
        assert files >= 2, "a single file leaves no history after a rotation"
        assert raw_mb >= _MIN_RAW_MB, f"{service}: {raw_mb:.0f} MB of history is too short"
        assert raw_mb <= _MAX_RAW_MB, f"{service}: {raw_mb:.0f} MB of raw history is too much"
        assert options["compress"] == "true", "rotated files must be gzipped"
