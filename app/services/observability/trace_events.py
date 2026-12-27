"""Live pipeline trace events for the execution-chain demo panel.

Every pipeline stage is already an OTel span, but spans land in a
collector — invisible to a live viewer. This module is the in-band
channel that makes the pipeline observable as it runs: typed
``TraceEvent`` objects multiplexed onto the per-request stream queue,
so the SSE connection that carries the answer also carries the story
of how it was produced (intent score, slot fills, retrieval hits,
claim-gate rewrites, LLM timing).

Design:
- ``TraceSink`` is published through a ContextVar around the graph task
  creation — asyncio copies context at task creation, the same
  propagation the LLM budget ContextVar relies on — so nodes emit
  without changing signatures.
- Emission is never-fail: a tracing fault must not be able to break
  chat (the sink swallows queue errors).
- With no sink active (non-stream path, flag off) every emit is a
  no-op, so the cost is one ContextVar read per event.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import count
from typing import Any


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One observable moment in the pipeline's execution.

    Attributes:
        stage: stable stage id ("cs.intent"); the frontend owns the
            display labels, the backend owns the vocabulary.
        status: event algebra — "start" → 0..n "detail" → "end"|"error".
        ms: stage duration in milliseconds, set on end/error.
        detail: JSON-safe stage payload (intent, hits, verdicts...).
    """

    stage: str
    status: str
    ms: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    sequence: int | None = None
    span_id: int | None = None
    parent_span_id: int | None = None

    def payload(self) -> dict[str, Any]:
        """Wire form for the SSE ``event: trace`` frame."""
        return {
            "stage": self.stage,
            "status": self.status,
            "ms": self.ms,
            "detail": self.detail,
            **({"sequence": self.sequence} if self.sequence is not None else {}),
            **({"span_id": self.span_id} if self.span_id is not None else {}),
            **({"parent_span_id": self.parent_span_id} if self.parent_span_id is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class _Span:
    stream: object
    stage: str
    span_id: int
    parent_id: int | None


_open_spans: contextvars.ContextVar[tuple[_Span, ...]] = contextvars.ContextVar(
    "cs_open_spans", default=()
)


class TraceSequence:
    """Correlate events in the producer task, before asynchronous delivery.

    Each request owns a counter. Async child tasks inherit the immutable span
    path at creation, so overlapping tools can close in either order without
    consuming each other's start event. No business IDs are sent to the UI.
    """

    def __init__(self) -> None:
        self._stream = object()
        self._numbers = count(1)

    def bind(self, event: TraceEvent) -> TraceEvent:
        number = next(self._numbers)
        path = _open_spans.get()
        parent = next((s for s in reversed(path) if s.stream is self._stream), None)
        span = _Span(self._stream, event.stage, number, parent.span_id if parent else None)
        if event.status == "start":
            _open_spans.set((*path, span))
        else:
            # An isolated detail or end gets its own ID. Attaching it to an
            # already completed invocation could change a prior result.
            for index in reversed(range(len(path))):
                active = path[index]
                if active.stream is self._stream and active.stage == event.stage:
                    span = active
                    if event.status in {"end", "error"}:
                        _open_spans.set(path[:index] + path[index + 1 :])
                    break
        return replace(event, sequence=number, span_id=span.span_id, parent_span_id=span.parent_id)


class TraceSink:
    """Fan-out of trace events onto the request's stream queue."""

    __slots__ = ("_queue", "_sequence")

    def __init__(self, queue: asyncio.Queue[Any]) -> None:
        self._queue = queue
        self._sequence = TraceSequence()

    def emit(self, event: TraceEvent) -> None:
        # Observability must never be able to fail the pipeline.
        with contextlib.suppress(Exception):
            self._queue.put_nowait(self._sequence.bind(event))


class CallbackTraceSink(TraceSink):
    """Fan trace events out to an observer callback instead of a queue.

    Bridges ``emit_trace`` emissions made from fire-and-forget
    background tasks (e.g. the post-mint graph upsert) into pipelines
    that forward events through an ``on_trace`` observer, so both
    channels reach the same live stream. The callback variant is not
    queue-bound: the observer already owns delivery.
    """

    __slots__ = ("_on_event",)

    def __init__(self, on_event: Callable[[TraceEvent], None]) -> None:
        self._on_event = on_event

    def emit(self, event: TraceEvent) -> None:
        # Observability must never be able to fail the pipeline.
        with contextlib.suppress(Exception):
            self._on_event(event)


_current_sink: contextvars.ContextVar[TraceSink | None] = contextvars.ContextVar(
    "cs_trace_sink", default=None
)


@contextmanager
def trace_sink_active(sink: TraceSink) -> Iterator[None]:
    """Publish the sink into the CURRENT context; tasks created inside
    the scope inherit it via asyncio's copy-at-task-creation semantics."""
    token = _current_sink.set(sink)
    previous_spans = _open_spans.set(())
    try:
        yield
    finally:
        _open_spans.reset(previous_spans)
        _current_sink.reset(token)


def emit_trace(
    stage: str, *, status: str = "detail", ms: float | None = None, **detail: Any
) -> None:
    """Push one trace event when a sink is active in this context.

    Keyword arguments beyond the named ones become the event detail —
    a one-liner at the point where the data exists.
    """
    sink = _current_sink.get()
    if sink is None:
        return
    sink.emit(TraceEvent(stage=stage, status=status, ms=ms, detail=detail))
