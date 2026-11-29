"""Prompt-variant registry with stable session hashing and shadow mode.

Changing a system prompt or swapping a generation model today is judged
by the full golden set plus feel. Production practice is a staged
rollout: split traffic between variants, compare them on the same
metrics, and run a new variant in shadow — its output recorded but never
returned — before it serves anyone. This module is that mechanism at
the smallest size that is still honest.

Design:

- ``VariantRegistry`` is loaded from a JSON file of variants; one is the
  default and the rest are experiments with a traffic ``share``.
- Assignment is a pure function of ``(session_id, registry)``: the same
  session always lands on the same variant, so a conversation is never
  served by two personas and a metric comparison is never polluted by
  mid-session switching.
- Shadow variants never serve: ``resolve`` still returns the serving
  variant for the reply, and exposes the shadow separately so the caller
  can run it as a side call and only count it.
- Shares are validated to sum to at most 1.0 and the registry is
  immutable after load; a malformed file degrades to the default variant
  alone, never to a crash.

The registry never touches the graph: the generator asks it which persona
to use for this session and records the answer in metadata and metrics.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Hash bucket count. 10_000 gives 0.01% resolution on shares, far finer
# than any experiment needs, and keeps the arithmetic exact in integers.
_BUCKETS = 10_000


@dataclass(frozen=True)
class Variant:
    """One prompt/model variant and how much traffic it may serve."""

    id: str
    system_prompt: str
    share: float = 0.0
    shadow: bool = False
    model_tag: str | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.id.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"variant id must be a simple identifier: {self.id!r}")
        if not 0.0 <= self.share <= 1.0:
            raise ValueError(f"variant {self.id}: share must be within [0, 1]")
        if not self.system_prompt.strip():
            raise ValueError(f"variant {self.id}: empty system prompt")
        if self.shadow and self.share:
            raise ValueError(f"variant {self.id}: a shadow variant must have share 0")


@dataclass(frozen=True)
class Assignment:
    """What the registry decided for one session."""

    serving: Variant
    shadow: Variant | None = None

    @property
    def serving_id(self) -> str:
        return self.serving.id


class VariantRegistry:
    """Immutable set of variants with deterministic session assignment."""

    def __init__(self, default: Variant, experiments: tuple[Variant, ...] = ()) -> None:
        self._default = default
        self._experiments = experiments
        serving = [v for v in experiments if not v.shadow]
        total = sum(v.share for v in serving)
        if total > 1.0 + 1e-9:
            raise ValueError(f"experiment shares sum to {total:.3f}, above 1.0")
        self._serving = serving
        self._shadows = tuple(v for v in experiments if v.shadow)
        # Pre-compute cumulative integer boundaries for exact bucketing.
        self._boundaries: list[tuple[int, Variant]] = []
        cursor = 0
        for variant in serving:
            cursor += round(variant.share * _BUCKETS)
            self._boundaries.append((cursor, variant))
        self._serving_buckets = cursor  # remaining buckets fall to default

    @property
    def default(self) -> Variant:
        return self._default

    @property
    def variants(self) -> tuple[Variant, ...]:
        return (self._default, *self._experiments)

    def resolve(self, session_id: int) -> Assignment:
        """Pure assignment: same session, same variant, every time."""
        bucket = _bucket_for(session_id)
        for boundary, variant in self._boundaries:
            if bucket < boundary:
                return Assignment(variant, self._pick_shadow(bucket))
        return Assignment(self._default, self._pick_shadow(bucket))

    def _pick_shadow(self, bucket: int) -> Variant | None:
        """Shadow variants run on a slice of traffic so their cost is bounded.

        Each shadow takes a contiguous slice of the leftover buckets, in
        order, sized by ``shadow_sample`` — never overlapping serving
        traffic, so a shadow call is always an extra call.
        """
        if not self._shadows or bucket < self._serving_buckets:
            return None
        leftover = _BUCKETS - self._serving_buckets
        if leftover <= 0:
            return None
        offset = (bucket - self._serving_buckets) % leftover
        slice_size = max(1, leftover // len(self._shadows))
        index = min(offset // slice_size, len(self._shadows) - 1)
        return self._shadows[index]

    @classmethod
    def from_file(cls, path: str | Path, default: Variant) -> VariantRegistry:
        """Load experiments from JSON; a bad file degrades to default-only.

        Expected shape::

            {"experiments": [
                {"id": "terser", "system_prompt": "...", "share": 0.1},
                {"id": "next", "system_prompt": "...", "shadow": true}
            ]}

        ``share`` is omitted (0) for shadow variants. Individual malformed
        entries are skipped with a warning; an unreadable file yields the
        default alone. The default always comes from code, never from the
        file, so a broken experiment can never take the product down.
        """
        file_path = Path(path)
        if not file_path.exists():
            logger.info("Variant registry file not found (%s); default variant only", file_path)
            return cls(default)
        try:
            raw: dict[str, Any] = json.loads(file_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Variant registry unreadable (%s): %s; default only", file_path, exc)
            return cls(default)
        experiments: list[Variant] = []
        for index, item in enumerate(raw.get("experiments", [])):
            try:
                experiments.append(
                    Variant(
                        id=str(item["id"]),
                        system_prompt=str(item["system_prompt"]),
                        share=float(item.get("share", 0.0)),
                        shadow=bool(item.get("shadow", False)),
                        model_tag=item.get("model_tag"),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping malformed variant #%d: %s", index, exc)
        try:
            return cls(default, tuple(experiments))
        except ValueError as exc:
            logger.error("Variant registry rejected (%s); default only", exc)
            return cls(default)


def _bucket_for(session_id: int) -> int:
    """Stable integer bucket in [0, _BUCKETS) for a session id.

    sha256 rather than Python's hash(): hash() is salted per process, so
    a session would land on different variants across replicas and
    restarts. The digest is truncated to 8 hex chars — plenty of entropy
    for ten thousand buckets.
    """
    digest = hashlib.sha256(f"variant:{session_id}".encode()).hexdigest()
    return int(digest[:8], 16) % _BUCKETS


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

_VARIANT_METRICS: dict[str, Any] = {}


def variant_metrics() -> dict[str, Any]:
    """Prometheus counters per variant, created once per process."""
    if not _VARIANT_METRICS:
        from prometheus_client import REGISTRY, Counter

        _VARIANT_METRICS["turns"] = Counter(
            "variant_turns_total",
            "Dialogue turns served by prompt variant",
            labelnames=["variant"],
            registry=REGISTRY,
        )
        _VARIANT_METRICS["shadow"] = Counter(
            "variant_shadow_runs_total",
            "Shadow-variant generations (recorded, never served)",
            labelnames=["variant"],
            registry=REGISTRY,
        )
    return _VARIANT_METRICS


def record_variant_turn(variant_id: str) -> None:
    variant_metrics()["turns"].labels(variant=variant_id).inc()


def record_shadow_run(variant_id: str) -> None:
    variant_metrics()["shadow"].labels(variant=variant_id).inc()


@dataclass(frozen=True)
class ShadowRecord:
    """One shadow generation: kept in memory only, never served or persisted."""

    variant_id: str
    session_id: int
    prompt_chars: int
    response_chars: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant_id,
            "session_id": self.session_id,
            "prompt_chars": self.prompt_chars,
            "response_chars": self.response_chars,
        }


class ShadowLog:
    """Bounded in-memory ring of shadow run outcomes (sizes only, no text).

    Shadow responses may contain customer data; only lengths are kept so
    a dump of this log can never leak a conversation.
    """

    def __init__(self, capacity: int = 500) -> None:
        self._capacity = max(1, capacity)
        self._records: list[ShadowRecord] = []

    def add(self, record: ShadowRecord) -> None:
        self._records.append(record)
        if len(self._records) > self._capacity:
            self._records = self._records[-self._capacity :]

    def snapshot(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self._records]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for record in self._records:
            out[record.variant_id] = out.get(record.variant_id, 0) + 1
        return out

    @property
    def capacity(self) -> int:
        return self._capacity
