"""Caller-side control of a running agent / chain: status events and cancel.

The caller creates a ``RunHandle``, passes it as ``run_handle`` in the invoke
input, and keeps a reference to poll ``snapshot()`` or call ``cancel()`` from
another thread. The handle lives in a contextvar, so code deep in the pipeline
reads it with ``emit`` / ``checkpoint`` and no signature changes; the LLM worker
pool copies the context, so it is visible there too.

With no handle every function here is a no-op. Cancel is cooperative: a running
LLM call or Timbr query is never interrupted — the run stops at the next
``checkpoint``.
"""
import contextlib
import contextvars
import threading
import time
from collections import deque
from typing import Any, Optional

CANCELLED_ERROR = "Cancelled by user"
_MAX_EVENTS = 200


class RunCancelled(Exception):
    """Raised at a checkpoint after the caller cancelled the run."""

    def __init__(self):
        super().__init__(CANCELLED_ERROR)


class RunHandle:
    """Thread-safe status / cancel object shared between the caller and a run."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._events = deque(maxlen=_MAX_EVENTS)
        self.status = "pending"
        # The run's query_id (the sys_agents_* rows' key), set once it is created.
        self.query_id: Optional[str] = None
        # Set by the first chain that records the cancel in the trace log, so
        # the enclosing chains do not record it again.
        self.cancel_traced = False
        # True once a checkpoint stopped the run. A cancel that arrives after the
        # last checkpoint does not stop it, so the run still ends ``done``.
        self.stopped = False
        # Result error of the last chain that finished under an outer binding
        # (``attach``); the outermost finishes last, so it decides the outcome.
        self.last_error: Optional[str] = None

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def emit(self, stage: str, detail: Any = None) -> None:
        try:
            with self._lock:
                self.status = stage
                self._events.append({"ts": time.time(), "stage": stage, "detail": detail})
        except Exception:
            pass

    def snapshot(self) -> dict:
        with self._lock:
            return {"status": self.status, "cancelled": self.cancelled, "query_id": self.query_id,
                    "events": list(self._events)}


_current: contextvars.ContextVar = contextvars.ContextVar("timbr_run_handle", default=None)


def current() -> Optional[RunHandle]:
    return _current.get()


def bind(handle: Any):
    """Make ``handle`` the current one. Returns a token for ``unbind``, or None
    when there is nothing to bind (no handle, or the same one already bound)."""
    if not isinstance(handle, RunHandle) or _current.get() is handle:
        return None
    return _current.set(handle)


def unbind(token, error: Any = None) -> None:
    """Undo ``bind`` and emit the run's terminal event. With a None token (the
    handle was bound further out) only record ``error`` for that outer binding."""
    if token is None:
        handle = _current.get()
        if handle is not None:
            handle.last_error = str(error) if error else None
        return
    handle = _current.get()
    if handle is not None:
        if is_cancelled():
            handle.emit("cancelled")
        elif error:
            handle.emit("error", str(error))
        else:
            handle.emit("done")
    _current.reset(token)


def emit(stage: str, detail: Any = None) -> None:
    handle = _current.get()
    if handle is not None:
        handle.emit(stage, detail)


def is_cancelled() -> bool:
    """True when a checkpoint stopped this run (not merely when a cancel was requested)."""
    handle = _current.get()
    return handle is not None and handle.stopped


def checkpoint(stage: Optional[str] = None, detail: Any = None) -> None:
    """Stop here if the caller cancelled; otherwise emit ``stage`` (when given)."""
    handle = _current.get()
    if handle is not None and handle.cancelled:
        handle.stopped = True
        raise RunCancelled()
    if stage:
        emit(stage, detail)


@contextlib.contextmanager
def attach(handle: RunHandle):
    """Bind ``handle`` for everything run inside the block, e.g. a LangGraph graph:

        with attach(handle):
            graph.invoke(state, config)

    Nodes and chains see the handle without it being in the graph state (a
    checkpointer cannot serialize it). Emits ``started`` on entry and
    ``done`` / ``error`` / ``cancelled`` on exit; exceptions propagate.
    """
    token = bind(handle)
    if token is not None:
        emit("started")
    error = None
    try:
        yield handle
    except BaseException as exc:
        error = exc
        raise
    finally:
        unbind(token, error or handle.last_error)
