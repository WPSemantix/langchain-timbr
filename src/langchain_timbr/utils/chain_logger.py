import atexit
import json
import logging
import queue
import threading
import time
import uuid6
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests

from ..config import log_flush_timeout, log_post_timeout, log_queue_size
from . import run_control
from .run_control import CANCELLED_ERROR

logger = logging.getLogger(__name__)

try:
    from importlib.metadata import version as _pkg_version
    _LANGCHAIN_TIMBR_VERSION = _pkg_version("langchain_timbr")
except Exception:
    _LANGCHAIN_TIMBR_VERSION = "unknown"


@dataclass
class AgentLogContext:
    """Carries all runtime state needed for logging a single agent/chain execution."""
    query_id: str
    agent_name: str
    url: str
    token: str
    chain_type: str
    start_time: datetime
    prompt: str
    enable_trace: bool
    current_step: Optional[str] = None
    retry_count: int = 0
    no_results_retry_count: int = 0
    ontology: Optional[str] = None
    schema: Optional[str] = None
    concept: Optional[str] = None
    is_delegated: bool = False
    trace_sequence: int = 0
    conversation_id: Optional[str] = None
    is_follow_up: Optional[bool] = None
    parent_query_id: Optional[str] = None
    verify_ssl: bool = True
    # Set once the history row is posted (which is what removes the running row).
    history_logged: bool = False
    # KB examples injected into the prompt: [{"knowledge_base": ..., "example_name": ...}].
    kb_examples: Optional[list] = None


def new_query_id() -> str:
    query_id = str(uuid6.uuid7())
    # The outermost run creates its id first; nested chains reuse it or log under their own.
    handle = run_control.current()
    if handle is not None and handle.query_id is None:
        handle.query_id = query_id
    return query_id


def new_trace_id() -> str:
    return str(uuid6.uuid7())


def _now() -> datetime:
    """UTC datetime."""
    return datetime.now(timezone.utc)


def _fmt(dt: datetime) -> str:
    """Format datetime as MySQL DATETIME string."""
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _clean(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Strip None values so the server uses its column defaults."""
    return {k: v for k, v in payload.items() if v is not None}


# --- background log dispatch -------------------------------------------------
# Telemetry must never sit on the caller's critical path: on a remote server the
# start + step posts alone cost seconds per run. Everything is handed to one
# worker thread through a FIFO queue, which keeps the posts in the order the
# server expects (running -> running_update_step -> history, where history
# deletes the running row) while a thread-per-post would not. The queue is
# bounded and drops rather than blocks, and an atexit flush gives short-lived
# processes a chance to drain before the interpreter tears the daemon down.
# All three are env-tunable: TIMBR_LOG_QUEUE_SIZE, TIMBR_LOG_FLUSH_TIMEOUT,
# TIMBR_LOG_POST_TIMEOUT.
_LOG_QUEUE_MAXSIZE = log_queue_size
_LOG_FLUSH_TIMEOUT = float(log_flush_timeout)
# Per-post HTTP timeout. Generous on purpose: a log server that is merely slow
# under load should still get its row, since nothing waits on it. The cost is
# that a server which is DOWN holds the worker for this long per post.
_LOG_POST_TIMEOUT = log_post_timeout
_log_queue: "queue.Queue[tuple]" = queue.Queue(maxsize=_LOG_QUEUE_MAXSIZE)
_log_worker: Optional[threading.Thread] = None
_log_worker_lock = threading.Lock()
_log_session = requests.Session()


def _log_worker_loop() -> None:
    while True:
        args = _log_queue.get()
        try:
            _safe_post(*args)
        finally:
            _log_queue.task_done()


def _ensure_log_worker() -> None:
    global _log_worker
    if _log_worker is None or not _log_worker.is_alive():
        with _log_worker_lock:
            if _log_worker is None or not _log_worker.is_alive():
                _log_worker = threading.Thread(
                    target=_log_worker_loop, name="timbr-chain-logger", daemon=True,
                )
                _log_worker.start()


def _flush_log_queue(timeout: float = _LOG_FLUSH_TIMEOUT) -> None:
    """Wait (bounded) for queued log posts to drain. Called at interpreter exit."""
    deadline = time.monotonic() + timeout
    while _log_queue.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.02)


atexit.register(_flush_log_queue)


def _dispatch(url: str, token: str, endpoint_path: str, payload: Dict[str, Any], verify_ssl: bool = True) -> None:
    """Queue a log post for the background worker. Never blocks the caller."""
    _ensure_log_worker()
    try:
        _log_queue.put_nowait((url, token, endpoint_path, payload, verify_ssl))
    except queue.Full:
        logger.warning("Chain log queue full — dropping post to %s", endpoint_path)


def _safe_post(url: str, token: str, endpoint_path: str, payload: Dict[str, Any], verify_ssl: bool = True) -> None:
    """Fire-and-forget HTTP POST. Never raises; logs failures at WARNING level."""
    try:
        endpoint = f"{url.rstrip('/')}{endpoint_path}"
        response = _log_session.post(
            endpoint, json=payload, auth=("token", token),
            timeout=_LOG_POST_TIMEOUT, verify=verify_ssl,
        )
        if not response.ok:
            logger.warning(
                "Chain log request to %s returned %s: %s",
                endpoint_path, response.status_code, response.text[:1000],
            )
    except Exception as exc:
        logger.warning("Chain log request to %s failed: %s", endpoint_path, exc)


def log_agent_start(
    ctx: AgentLogContext,
    ontology: Optional[str] = None,
    schema: Optional[str] = None,
    additional_options: Optional[str] = "{}",
) -> None:
    """POST to sys_agents_running — called when execution begins."""
    _dispatch(ctx.url, ctx.token, "/timbr-server/log_agent/running", _clean({
        "query_id":               ctx.query_id,
        "agent_name":             ctx.agent_name,
        "chain_type":             ctx.chain_type,
        "ontology":               ontology or "",
        "schema":                 schema or "",
        "question":               ctx.prompt,
        "start_time":             _fmt(ctx.start_time),
        "current_step":           ctx.current_step or "",
        "retry_count":            ctx.retry_count,
        "no_results_retry_count": ctx.no_results_retry_count,
        "concept":                ctx.concept,
        "conversation_id":        ctx.conversation_id,
        "additional_options":     additional_options,
    }), verify_ssl=ctx.verify_ssl)


def log_agent_step(ctx: AgentLogContext) -> None:
    """POST step update to sys_agents_running — called at each step transition."""
    _dispatch(ctx.url, ctx.token, "/timbr-server/log_agent/running_update_step", _clean({
        "query_id":               ctx.query_id,
        "agent_name":             ctx.agent_name,
        "ontology":               ctx.ontology,
        "current_step":           ctx.current_step or "",
        "retry_count":            ctx.retry_count,
        "no_results_retry_count": ctx.no_results_retry_count,
        "concept":                ctx.concept,
    }), verify_ssl=ctx.verify_ssl)


def log_agent_history(
    ctx: AgentLogContext,
    ontology: Optional[str],
    schema: Optional[str],
    concept: Optional[str],
    generated_sql: Optional[str],
    rows_returned: Optional[int],
    status: str,
    failed_at_step: Optional[str],
    error: Optional[str],
    reasoning_status: Optional[str],
    usage_metadata: dict,
    answer_generated: bool,
    llm_type: Optional[str],
    llm_model: Optional[str],
    identify_concept_reason: Optional[str] = None,
    generate_sql_reason: Optional[str] = None,
    generate_sql_reasons: Optional[list] = None,
    identify_concept_chain_duration: Optional[int] = None,
    generate_sql_chain_duration: Optional[int] = None,
    answer_chain_duration: Optional[int] = None,
    reasoning_duration: Optional[int] = None,
    validate_sql_duration: Optional[int] = None,
    memory_context_duration: Optional[int] = None,
    technical_context_duration: Optional[int] = None,
    metadata_context_duration: Optional[int] = None,
    answer: Optional[str] = None,
    has_results: Optional[bool] = None,
    results: Optional[Any] = None,
    additional_options: Optional[str] = "{}",
) -> None:
    """POST to sys_agents_history — triggers server-side deletion of the running row."""
    end_time = _now()
    wall_clock_ms = int((end_time - ctx.start_time).total_seconds() * 1000)
    _sub_total_ms = sum(
        d for d in [
            generate_sql_chain_duration,
            answer_chain_duration
        ]
        if d is not None
    )
    duration_ms = max(wall_clock_ms, _sub_total_ms)

    post_params = {
        "query_id":                        ctx.query_id,
        "agent_name":                      ctx.agent_name,
        "ontology":                        ontology or "",
        "schema":                          schema or "",
        "question":                        ctx.prompt,
        "start_time":                      _fmt(ctx.start_time),
        "end_time":                        _fmt(end_time),
        "duration":                        duration_ms,
        "identify_concept_chain_duration": identify_concept_chain_duration,
        "generate_sql_chain_duration":     generate_sql_chain_duration,
        "answer_chain_duration":           answer_chain_duration,
        "reasoning_duration":              reasoning_duration,
        "validate_sql_duration":           validate_sql_duration,
        "memory_context_duration":         memory_context_duration,
        "technical_context_duration":      technical_context_duration,
        "metadata_context_duration":       metadata_context_duration,
        "status":                          status,
        "failed_at_step":                  failed_at_step,
        "concept":                         concept,
        "generated_sql":                   generated_sql,
        "rows_returned":                   rows_returned,
        "error":                           error,
        "reasoning_status":                reasoning_status,
        "total_tokens":                    _sum_token_field(usage_metadata, "total_tokens", "approximate"),
        "input_tokens":                    _sum_token_field(usage_metadata, "input_tokens"),
        "output_tokens":                   _sum_token_field(usage_metadata, "output_tokens"),
        "retry_count":                     ctx.retry_count,
        "no_results_retry_count":          ctx.no_results_retry_count,
        "answer_generated":                answer_generated,
        "chain_trace_enabled":             ctx.enable_trace,
        "has_results":                     has_results,
        "is_follow_up":                  ctx.is_follow_up,
        # "summarized_question":           None,   # future
        # "summarized_answer":             None,   # future
        "parent_query_id":               ctx.parent_query_id,
        "langchain_timbr_version":         _LANGCHAIN_TIMBR_VERSION,
        "llm_type":                        llm_type or "",
        "llm_model":                       llm_model or "",
        "identify_concept_reason":         identify_concept_reason,
        "generate_sql_reason":             generate_sql_reason,
        "generate_sql_reasons":            generate_sql_reasons,
        "answer":                          answer,
        "conversation_id":                 ctx.conversation_id,
        "additional_options":              additional_options,
    }

    if has_results and results is not None:
        post_params["results"] = results

    if ctx.kb_examples:
        post_params["additional_options"] = _with_option(post_params["additional_options"], "kb_examples", ctx.kb_examples)

    _dispatch(ctx.url, ctx.token, "/timbr-server/log_agent/history", _clean(post_params), verify_ssl=ctx.verify_ssl)
    ctx.history_logged = True


def log_agent_failure(
    ctx: Optional[AgentLogContext],
    error: str,
    llm=None,
    usage_metadata: Optional[dict] = None,
) -> None:
    """Close the running row of an execution that failed before posting its history.

    The running row is only removed by a history post, so a failure that skips
    it leaves the execution shown as running forever. No-op when there is no
    context or its history was already posted.
    """
    if ctx is None or ctx.history_logged:
        return
    log_agent_history(
        ctx=ctx,
        ontology=ctx.ontology,
        schema=ctx.schema,
        concept=ctx.concept,
        generated_sql=None,
        rows_returned=None,
        status=determine_status(None, error),
        failed_at_step=ctx.current_step,
        error=error,
        reasoning_status=None,
        usage_metadata=usage_metadata or {},
        answer_generated=False,
        llm_type=get_llm_type(llm),
        llm_model=get_llm_model(llm),
    )


def log_chain_trace(
    ctx: AgentLogContext,
    chain_type: str,
    start_time: datetime,
    status: str,
    ontology: Optional[str] = None,
    concept: Optional[str] = None,
    schema: Optional[str] = None,
    question: Optional[str] = None,
    chain_output: Optional[dict] = None,
    generated_sql: Optional[str] = None,
    is_sql_valid: Optional[bool] = None,
    rows_returned: Optional[int] = None,
    error: Optional[str] = None,
    reasoning_status: Optional[str] = None,
    usage_metadata: Optional[dict] = None,
    retry_attempt: int = 0,
    additional_options: Optional[str] = "{}",
    duration_ms: Optional[int] = None,
) -> None:
    """POST a single chain step row to sys_agents_chain_trace_log. No-op when trace is disabled.

    ``duration_ms`` (optional) is the step's measured duration; the row then ends
    at ``start_time + duration_ms`` rather than now (a sub-step logged after it ran).
    """
    if not ctx.enable_trace:
        return

    ctx.trace_sequence += 1
    if duration_ms is None:
        end_time = _now()
        duration_ms = int((end_time - start_time).total_seconds() * 1000)
    else:
        from datetime import timedelta
        end_time = start_time + timedelta(milliseconds=duration_ms)
    meta = usage_metadata or {}

    payload = _clean({
        "trace_id":           new_trace_id(), #ctx.conversation_id or ctx.query_id,
        "query_id":           ctx.query_id,
        "agent_name":         ctx.agent_name,
        "chain_type":         chain_type,
        "ontology":           ontology,
        "sequence":           ctx.trace_sequence,
        "retry_attempt":      retry_attempt,
        "start_time":         _fmt(start_time),
        "end_time":           _fmt(end_time),
        "duration":           duration_ms,
        "status":             status,
        "concept":            concept,
        "schema":             schema,
        "question":           question,
        "chain_output":       chain_output,
        "generated_sql":      generated_sql,
        "is_sql_valid":       is_sql_valid,
        "rows_returned":      rows_returned,
        "error":              error,
        "reasoning_status":   reasoning_status,
        "input_tokens":       _sum_token_field(meta, "input_tokens"),
        "output_tokens":      _sum_token_field(meta, "output_tokens"),
        "total_tokens":       _sum_token_field(meta, "total_tokens", "approximate"),
        "additional_options": additional_options,
    })
    _dispatch(ctx.url, ctx.token, "/timbr-server/log_agent/trace", payload, ctx.verify_ssl)


def determine_status(rows: Optional[list], error: Optional[str]) -> str:
    """Map execution outcome to a status string for sys_agents_history."""
    if error and CANCELLED_ERROR.lower() in str(error).lower():
        return "cancelled"
    if error and "timed out" in str(error).lower():
        return "timeout"
    if error:
        return "failed"
    if not rows or all(
        all(v is None for v in (row.values() if isinstance(row, dict) else row))
        for row in rows
    ):
        return "completed_no_results"
    return "completed"


def get_llm_type(llm) -> Optional[str]:
    if llm is None:
        return None
    for attr in ("_llm_type", "llm_type"):
        try:
            val = getattr(llm, attr, None)
            if val:
                return str(val)
        except Exception:
            continue
    return None


def get_llm_model(llm) -> Optional[str]:
    if llm is None:
        return None
    for attr in ("model_name", "model", "deployment_name", "model_id"):
        try:
            val = getattr(llm, attr, None)
            if val:
                return str(val)
            elif hasattr(llm, "client") and llm.client and hasattr(llm.client, attr):
                val = getattr(llm.client, attr, None)
                if val:
                    return str(val)
        except Exception:
            continue
    return None


def _with_option(additional_options: Optional[str], key: str, value: Any) -> str:
    """``additional_options`` (a JSON object string) with ``key`` set; unchanged if it is not JSON."""
    try:
        options = json.loads(additional_options or "{}")
    except (TypeError, ValueError):
        return additional_options
    if not isinstance(options, dict):
        return additional_options
    options[key] = value
    return json.dumps(options)


def query_corrected_options(query_corrected: Optional[str]) -> str:
    """Trace ``additional_options`` recording the validation error a query was corrected for."""
    return _with_option("{}", "query_corrected", query_corrected) if query_corrected else "{}"


def kb_examples_used(memory_ctx) -> Optional[list]:
    """Which KB examples a resolved memory context put into the prompt (name + KB only)."""
    examples = getattr(memory_ctx, "kb_examples", None) or []
    used = [
        {"knowledge_base": e.get("knowledge_base") or "", "example_name": e.get("example_name") or ""}
        for e in examples if isinstance(e, dict)
    ]
    return used or None


def usage_from_result(result: Optional[dict]) -> dict:
    """All per-call usage of a chain result (its ``*_usage_metadata`` dicts), merged.

    The per-call keys (``generate_sql``, ``answer_question``, ...) differ between
    chains, so merging keeps every call once.
    """
    usage: dict = {}
    for key, value in (result or {}).items():
        if key.endswith("usage_metadata") and isinstance(value, dict):
            for call_key, call_usage in value.items():
                if isinstance(call_usage, dict):
                    usage.setdefault(call_key, call_usage)
    return usage


def _sum_token_field(usage_metadata: dict, field: str, fallback_field: Optional[str] = None) -> int:
    """Sum a token count field across all nested usage metadata dicts."""
    total = 0
    for value in usage_metadata.values():
        if isinstance(value, dict):
            val = value.get(field, value.get(fallback_field, 0) if fallback_field else 0)
            if isinstance(val, (int, float)):
                total += int(val)
    return total
