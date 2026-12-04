import threading
from typing import Any, Dict, List, Optional
from langchain_core.runnables import Runnable

from . import run_control

try:
    from langsmith import trace as ls_trace
    _LANGSMITH_AVAILABLE = True
except ImportError:
    _LANGSMITH_AVAILABLE = False


# Re-entrancy guard for the once-per-question version refresh. An agent runs
# several chains for one question (generate -> validate -> execute), and each
# goes through ``invoke``; without this, one question would force a probe per
# chain instead of one. Thread-local because a thread serves one question at a
# time under ``gunicorn --threads N``.
_question_scope = threading.local()


def _init_chain_context(ctx: Optional[dict]) -> dict:
    """Initialize or ensure a chain_context dict has the required sub-dicts."""
    if ctx is None:
        ctx = {}
    ctx.setdefault("duration", {})
    ctx.setdefault("reasoning", {})
    ctx.setdefault("tokens", {})
    ctx.setdefault("memory", None)
    return ctx


class Chain(Runnable):
    """
    Compatibility base class that mimics the legacy langchain.chains.base.Chain
    interface (removed in langchain 1.x).

    Subclasses should implement:
      - ``_call(self, inputs, run_manager=None) -> dict``
      - ``input_keys`` property
      - ``output_keys`` property
    """

    def __init__(self, **kwargs):
        self._received_log_ctx = None
        self._received_chain_context = None
        # Log context this chain created itself (standalone run). The chain that
        # opens a running-log row is the one responsible for closing it.
        self._owned_log_ctx = None

    @property
    def input_keys(self) -> List[str]:
        return []

    @property
    def output_keys(self) -> List[str]:
        return []

    def _call(self, inputs: Dict[str, Any], run_manager=None) -> Dict[str, Any]:
        raise NotImplementedError

    # ---- once-per-question ontology-version refresh ------------------------

    def _refresh_ontology_version(self) -> None:
        """Hook: refresh the ontology version once, at the start of a question.

        A no-op here, because the base class has no connection of its own.
        Chains that hold connection parameters override it (one line, calling
        ``_refresh_version_for``), so an ontology edit is visible to the *next
        question* rather than up to ``CACHE_TIMEOUT`` later.

        A chain that does not override degrades safely: it falls back to the
        shared probe's throttle and loses the promptness, never correctness.
        """
        return None

    @staticmethod
    def _refresh_version_for(conn_params) -> None:
        """Force one shared-probe refresh for ``conn_params``.

        Failures are swallowed on purpose. This runs before the question starts,
        and a probe that cannot reach the server must not be the thing that
        fails the request — the throttled path will pick the version up within
        ``CACHE_TIMEOUT``, and any real connectivity problem surfaces on the very
        next query with a better message.
        """
        try:
            # Read the switch at call time, not import time, so it can be
            # toggled (tests turn it off — a unit test should not do network
            # I/O just to start a chain).
            from .. import config

            if not config.version_refresh_per_question:
                return
            from .timbr_utils import get_ontology_version

            get_ontology_version(conn_params, force=True)
        except Exception:
            pass

    def _enter_question_scope(self) -> bool:
        """Refresh the version if this is the outermost invoke on this thread."""
        if getattr(_question_scope, "active", False):
            return False
        _question_scope.active = True
        try:
            self._refresh_ontology_version()
        except Exception:
            pass
        return True

    @staticmethod
    def _exit_question_scope(owns_scope: bool) -> None:
        if owns_scope:
            _question_scope.active = False

    def _close_owned_log_on_error(self, error, result: Optional[dict] = None) -> None:
        """Post the failure for a running-log row this chain opened and never closed."""
        ctx = getattr(self, "_owned_log_ctx", None)
        if not error or ctx is None:
            return
        try:
            from .chain_logger import log_agent_failure, usage_from_result

            # The tokens spent before the failure belong in the history row too.
            log_agent_failure(ctx, str(error), llm=getattr(self, "_llm", None),
                              usage_metadata=usage_from_result(result))
        except Exception:
            pass

    def _record_cancel(self, start_time) -> None:
        """Record a cancelled run: one ``cancelled`` trace row from the innermost
        chain that saw it, and the history row this chain opened (if any)."""
        try:
            from .chain_logger import log_chain_trace

            handle = run_control.current()
            ctx = self._owned_log_ctx or self._received_log_ctx
            if handle is not None and not handle.cancel_traced and ctx is not None:
                handle.cancel_traced = True
                log_chain_trace(
                    ctx=ctx,
                    chain_type=self.__class__.__name__,
                    start_time=start_time,
                    status="cancelled",
                    question=ctx.prompt,
                    ontology=ctx.ontology,
                    concept=ctx.concept,
                    error=run_control.CANCELLED_ERROR,
                )
        except Exception:
            pass
        self._close_owned_log_on_error(run_control.CANCELLED_ERROR)

    def _call_with_log_closure(self, input: Dict[str, Any]) -> Dict[str, Any]:
        """Run ``_call``; a failure — raised or returned as ``error`` — is written
        to the log so the execution does not stay in 'running'."""
        from datetime import datetime, timezone

        self._owned_log_ctx = None
        start_time = datetime.now(timezone.utc)
        try:
            result = self._call(input)
        except Exception as exc:
            if run_control.is_cancelled():
                self._record_cancel(start_time)
                raise run_control.RunCancelled() from exc
            self._close_owned_log_on_error(exc)
            raise
        self._close_owned_log_on_error(result.get("error"), result)
        result["chain_context"] = self._received_chain_context
        return result

    def _run(self, input: Dict[str, Any]) -> Dict[str, Any]:
        if _LANGSMITH_AVAILABLE:
            with ls_trace(name=self.__class__.__name__, run_type="chain", inputs={"input": input}) as rt:
                result = self._call_with_log_closure(input)
                rt.end(outputs=result)
                return result
        return self._call_with_log_closure(input)

    def invoke(self, input: Dict[str, Any], config=None, log_ctx=None, **kwargs) -> Dict[str, Any]:
        self._received_log_ctx = log_ctx
        self._received_chain_context = _init_chain_context(input.get("chain_context"))
        owns_scope = self._enter_question_scope()
        run_token = run_control.bind(input.get("run_handle"))
        if run_token is not None:
            run_control.emit("started")
        error = None
        try:
            result = self._run(input)
            error = result.get("error")
            return result
        except Exception as exc:
            error = exc
            raise
        finally:
            self._exit_question_scope(owns_scope)
            run_control.unbind(run_token, error)

    async def ainvoke(self, input: Dict[str, Any], config=None, log_ctx=None, **kwargs) -> Dict[str, Any]:
        return self.invoke(input, config=config, log_ctx=log_ctx, **kwargs)
