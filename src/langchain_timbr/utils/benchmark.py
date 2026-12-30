"""
LLM Benchmark utility for evaluating Timbr SQL agent performance.

Runs a set of questions through a Timbr agent and scores each result with an
LLM judge. When the expected rows are available, the judge compares the agent's
rows with them blind, in a fresh context, without knowing which set is which.

Usage::

    from langchain_timbr import run_benchmark

    # Queries provided inline (questions-enhanced dict format)
    results = run_benchmark(
        agent="my_agent",
        queries={
            "Q1": {"question": "How many active policies are there?"},
            "Q2": {"question": "Total premium amount?", "correct_sql": "SELECT SUM(...)"}
        }
    )

    # Queries pulled from the agent's 'questions' option in sys_agents_options
    results = run_benchmark(agent="my_agent")
"""

import base64
import copy
import json
import logging
import random
import re
import uuid
import warnings
from datetime import datetime
from difflib import SequenceMatcher
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple, Union

import requests

from pytimbr_api import timbr_http_connector

from .. import config
from langchain_timbr import create_timbr_sql_agent, GenerateTimbrSqlChain
from ..llm_wrapper.llm_wrapper import LlmWrapper
from .prompt_service import (
    get_benchmark_judge_prompt_template,
    get_benchmark_judge_results_prompt_template,
)
from .error_classes import INFRA, NON_RETRYABLE, classify_error
from .timbr_utils import get_timbr_agent_options, get_timbr_benchmark_info, build_server_url
from .timbr_llm_utils import (
    LLM_OUTPUT_RETRIES, LLMOutputError, _extract_json, _response_text, _with_output_feedback,
)

try:
    # from .._version import __version__ as _langchain_timbr_version
    from importlib.metadata import version
    _langchain_timbr_version = version("langchain_timbr")
    if '.dev' in _langchain_timbr_version:
        _langchain_timbr_version = _langchain_timbr_version.split('.dev')[0] + '.dev'
except ImportError:
    _langchain_timbr_version = "unknown"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Expected-value helpers (concept / ontology checks)
# ---------------------------------------------------------------------------

def _normalize_value(value: Any) -> Any:
    """Normalize a value for comparison (handle None, convert numbers, etc.)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _matches_expected_value(expected_value: Any, selected_value: Any) -> Optional[bool]:
    """Compare expected and selected values using normalization.

    Returns:
        ``True`` when expected value is missing, otherwise ``True``/``False``.
    """
    if expected_value is None:
        return True
    return _normalize_value(expected_value) == _normalize_value(selected_value)


# ---------------------------------------------------------------------------
# Scoring labels (infra errors, low evidence, KB items, rates)
# ---------------------------------------------------------------------------

INFRA_ERROR = "infra_error"
"""Status of a question that failed for a reason no SQL could fix (server down, no permission)."""

_PASSING = ("correct", "partial")

# A KB example counts as the benchmark question itself at this similarity or above.
_SAME_QUESTION_RATIO = 0.9


def _is_zero_or_null(value: Any) -> bool:
    if value is None:
        return True
    try:
        return float(value) == 0
    except (TypeError, ValueError):
        return str(value).strip() == ""


def _is_trivial_result(rows: Optional[List[Dict[str, Any]]]) -> bool:
    """No rows, or one row holding a single 0 / NULL value."""
    if not rows:
        return True
    if len(rows) != 1 or not isinstance(rows[0], dict) or len(rows[0]) != 1:
        return False
    return _is_zero_or_null(next(iter(rows[0].values())))


def _normalize_question(text: str) -> str:
    return re.sub(r"[\W_]+", " ", (text or "").lower()).strip()


def _is_same_question(a: str, b: str) -> bool:
    na, nb = _normalize_question(a), _normalize_question(b)
    if not na or not nb:
        return False
    return na == nb or SequenceMatcher(None, na, nb).ratio() >= _SAME_QUESTION_RATIO


def _kb_items(llm_result: Dict[str, Any], question: str) -> Optional[List[Dict[str, Any]]]:
    """The KB examples the agent's prompt used; ``None`` when the result does not say."""
    chain_context = llm_result.get("chain_context")
    memory = chain_context.get("memory") if isinstance(chain_context, dict) else None
    if memory is None:
        return None
    return [
        {
            "knowledge_base": e.get("knowledge_base") or "",
            "example_name": e.get("example_name") or "",
            "question": e.get("question") or "",
            "same_question": _is_same_question(e.get("question") or "", question),
        }
        for e in (getattr(memory, "kb_examples", None) or [])
        if isinstance(e, dict)
    ]


def _rate(count: int, total: int) -> float:
    return round(count / total * 100, 2) if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Judge helpers
# ---------------------------------------------------------------------------

_DEPRECATED_MECHANISM_MESSAGE = (
    "Benchmark scoring always uses the LLM judge; '{name}' is deprecated and ignored."
)

# "Result A" / "result B" in the judge's reasoning, mapped back to the real origin.
_RESULT_LABEL_RE = re.compile(r"\bresult\s+([AB])\b", re.IGNORECASE)


# Sent with the expected answer: without it the judge grades the SQL and overlooks a wrong value.
_COMPARE_WITH_EXPECTED_ANSWER = (
    "The expected answer is known to be correct. Base the assessment on whether the generated answer and "
    "executed result agree with it: a different answer is incorrect, even when the SQL looks right, and a "
    "partly matching one is partial. Ignore differences in wording, number formatting and rounding.\n"
    "The same items and values in a different order are never incorrect:\n"
    "- correct, when the question does not explicitly ask for sorting (\"top 3\" alone does not)\n"
    "- correct, when only items with equal values are swapped (e.g. A 9, B 5, C 5 and A 9, C 5, B 5)\n"
    "- partial, when the question explicitly asks for sorting (e.g. \"highest first\", \"sorted by\") and the "
    "executed result is not sorted that way"
)
_EXPECTED_ANSWER_AS_GUIDE = (
    "The expected answer is known to be correct. The candidate SQL was not executed, so its result is unknown: "
    "use the expected answer only as a guide to what the query should return."
)


def _warn_deprecated_mechanism(name: str, stacklevel: int = 3) -> None:
    warnings.warn(
        _DEPRECATED_MECHANISM_MESSAGE.format(name=name),
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _rows_to_json(rows: List[Dict[str, Any]]) -> str:
    """Serialize result rows for the judge. Non-JSON values (dates, decimals) become strings."""
    return json.dumps(rows, default=str, ensure_ascii=False)


def _restore_result_labels(reasoning: str, labels: Dict[str, str]) -> str:
    """Rewrite the blind "Result A/B" labels in the judge's reasoning to the real origins."""
    def _replace(match: "re.Match[str]") -> str:
        label = labels[match.group(1).upper()]
        before = reasoning[:match.start()].rstrip()
        sentence_start = not before or before.endswith((".", "!", "?", ":"))
        return label[0].upper() + label[1:] if sentence_start else label
    return _RESULT_LABEL_RE.sub(_replace, reasoning)


# ---------------------------------------------------------------------------
# BenchmarkScorer
# ---------------------------------------------------------------------------

class BenchmarkScorer:
    """
    Score benchmark results with an LLM judge.

    Every verdict is a fresh, stateless LLM call with no chain or memory context.

    * When both the agent's rows and the expected rows (from ``correct_sql``) are
      available, the judge compares the two JSON row sets **blind**: they are
      labelled "Result A" / "Result B" in random order, with no SQL and no hint of
      which set came from the agent.
    * Otherwise (``generate_sql_only`` execution, no ``correct_sql``, or the
      expected query failed) the judge evaluates the candidate SQL against the
      question, alongside the reference SQL when one exists. When there is an
      ``expected_answer``, the judge also compares the agent's answer and rows with it.
    """

    def __init__(
        self,
        conn_params: Dict[str, Any],
        llm: Optional[Any] = None,
        use_deterministic: Optional[bool] = None,
        use_llm_judge: Optional[bool] = None,
        rng: Optional[random.Random] = None,
    ):
        """
        Args:
            conn_params: Timbr connection parameters (url, token, ontology, …).
                         Used to fetch the benchmark-judge prompt templates from the API.
            llm: An LlmWrapper instance (or compatible LangChain LLM) used as the judge.
            use_deterministic: Deprecated and ignored.
            use_llm_judge: Deprecated and ignored.
            rng: Random source for the blind A/B ordering (injectable for tests).
        """
        if use_deterministic is not None:
            _warn_deprecated_mechanism("use_deterministic")
        if use_llm_judge is not None:
            _warn_deprecated_mechanism("use_llm_judge")
        self.conn_params = conn_params
        self.llm = llm
        self._rng = rng or random.Random()

        # Lazy-loaded template wrappers (fetched on first judge call)
        self._results_prompt_template: Optional[Any] = None
        self._sql_prompt_template: Optional[Any] = None
        self._results_template_warned = False

    # ------------------------------------------------------------------
    # Public scoring entry-point
    # ------------------------------------------------------------------

    def score_result(
        self,
        question: str,
        generated_sql: str,
        answer: str = "",
        generated_rows: Optional[List[Dict[str, Any]]] = None,
        expected_sql: Optional[str] = None,
        expected_answer: Optional[str] = None,
        expected_rows: Optional[List[Dict[str, Any]]] = None,
        execution_error: Optional[str] = None,
        execution_mode: str = "full",
        expected_rows_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Score a single benchmark result.

        Args:
            answer: The agent's answer text; judged only against ``expected_answer``.
            expected_answer: The known correct answer. Used when there are no
                ``expected_rows`` to compare with.
            expected_rows: Rows returned by ``correct_sql``; ``None`` when unavailable.
            expected_rows_error: Why ``correct_sql`` could not be executed, if it failed.

        Returns a dict with keys:
            ``assessment``    – ``"correct"``, ``"partial"``, ``"incorrect"``, or ``"infra_error"``
                                when the query or the judge failed for a reason no SQL could fix
                                (server unreachable, timeout, no permission)
            ``scoring_method``– ``"llm_judge"``, ``"error"`` when no verdict was produced, or ``"infra"``
            ``reasoning``     – human-readable explanation string
            ``error_class``   – only for ``"infra_error"``: ``"infra"`` or ``"permission"``
        """
        error_class = classify_error(execution_error) if execution_error else None
        if error_class:
            return _infra_result(f"Query failed to execute: {execution_error}"[:5000], error_class)

        if not generated_sql or not generated_sql.strip():
            return _error_result("No SQL query was generated")

        if execution_mode == "full" and execution_error:
            return _error_result(f"Query failed to execute: {execution_error}"[:5000])

        if self.llm is None:
            return _error_result("No LLM is configured for the benchmark judge")

        has_expected_answer = expected_answer not in (None, "")
        basis = "the question and the expected answer" if has_expected_answer else "the question"
        try:
            if execution_mode == "full" and expected_rows is not None:
                verdict = self._judge_results_blind(question, generated_rows or [], expected_rows)
                if verdict is not None:
                    return verdict
                note = f"The results judge prompt is unavailable, so the SQL was judged against {basis}."
            elif execution_mode == "full" and expected_rows_error:
                note = (
                    f"The reference SQL failed to execute ({expected_rows_error}), "
                    f"so the SQL was judged against {basis}."
                )
            elif execution_mode == "full":
                note = f"No reference SQL was provided, so the SQL was judged against {basis}."
            else:
                note = ""

            answer_context = expected_answer_context = ""
            if has_expected_answer:
                instruction = _EXPECTED_ANSWER_AS_GUIDE
                if execution_mode == "full":
                    instruction = _COMPARE_WITH_EXPECTED_ANSWER
                    rows = generated_rows or []
                    answer_context = (
                        f"**Generated Answer:**\n{answer or '(no answer generated)'}\n\n"
                        f"**Executed Result** ({len(rows)} rows):\n```json\n{_rows_to_json(rows)}\n```\n\n"
                    )
                expected_answer_context = f"**Expected Answer:**\n{expected_answer}\n\n{instruction}\n\n"

            verdict = self._judge_sql(
                question, generated_sql, expected_sql, answer_context, expected_answer_context
            )
            if note:
                verdict["reasoning"] = f"{verdict['reasoning']} ({note})".strip()
            return verdict

        except Exception as exc:
            logger.warning(f"LLM judge scoring failed: {exc}")
            error_class = classify_error(exc)
            if error_class:
                return _infra_result(f"LLM judge scoring failed: {str(exc)}"[:5000], error_class)
            return _error_result(f"LLM judge scoring failed: {str(exc)}")

    # ------------------------------------------------------------------
    # Judge implementations
    # ------------------------------------------------------------------

    def _judge_results_blind(
        self,
        question: str,
        generated_rows: List[Dict[str, Any]],
        expected_rows: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Compare the two row sets blind. Returns ``None`` when the template is unavailable."""
        generated_first = self._rng.random() < 0.5
        if generated_first:
            rows_a, rows_b = generated_rows, expected_rows
            labels = {"A": "agent result", "B": "expected result"}
        else:
            rows_a, rows_b = expected_rows, generated_rows
            labels = {"A": "expected result", "B": "agent result"}

        if self._results_template_warned:
            return None

        try:
            if self._results_prompt_template is None:
                self._results_prompt_template = get_benchmark_judge_results_prompt_template(
                    conn_params=self.conn_params
                )
            messages = self._results_prompt_template.format_messages(
                question=question,
                result_a=_rows_to_json(rows_a),
                result_a_row_count=len(rows_a),
                result_b=_rows_to_json(rows_b),
                result_b_row_count=len(rows_b),
            )
        except Exception as exc:
            # An older platform does not serve this template; judge the SQL instead.
            if not self._results_template_warned:
                logger.warning(f"Benchmark results judge template unavailable, judging SQL instead: {exc}")
                self._results_template_warned = True
            return None

        assessment, reasoning = self._ask_judge(messages)
        return {
            "assessment": assessment,
            "reasoning": _restore_result_labels(reasoning, labels),
            "scoring_method": "llm_judge",
        }

    def _judge_sql(
        self,
        question: str,
        generated_sql: str,
        expected_sql: Optional[str],
        answer_context: str = "",
        expected_answer_context: str = "",
    ) -> Dict[str, Any]:
        """Judge the candidate SQL against the question (and the reference SQL / expected answer, when given)."""
        if self._sql_prompt_template is None:
            self._sql_prompt_template = get_benchmark_judge_prompt_template(
                conn_params=self.conn_params
            )

        expected_sql_context = (
            f"**Reference SQL Query:**\n```sql\n{expected_sql}\n```\n\n" if expected_sql else ""
        )
        messages = self._sql_prompt_template.format_messages(
            question=question,
            generated_sql=generated_sql,
            answer_context=answer_context,
            expected_sql_context=expected_sql_context,
            expected_answer_context=expected_answer_context,
        )
        assessment, reasoning = self._ask_judge(messages)
        return {
            "assessment": assessment,
            "reasoning": reasoning,
            "scoring_method": "llm_judge",
        }

    def _ask_judge(self, messages: List[Any]) -> Tuple[str, str]:
        """Send *messages* to the judge in a single fresh call; returns (assessment, reasoning).

        A verdict that is not a JSON object is sent back to the judge, with the
        parser error, for correction.
        """
        attempt_messages = messages
        for attempt in range(LLM_OUTPUT_RETRIES + 1):
            response = self.llm(attempt_messages)
            try:
                evaluation = _extract_json(_response_text(response))
                if not isinstance(evaluation, dict):
                    raise LLMOutputError("the response must be a JSON object with 'assessment' and 'reasoning'.")
                break
            except LLMOutputError as exc:
                if attempt == LLM_OUTPUT_RETRIES:
                    raise
                attempt_messages = _with_output_feedback(self.llm, messages, response, exc)

        assessment = str(evaluation.get("assessment", "incorrect")).strip().lower()
        if assessment not in ("correct", "partial", "incorrect"):
            assessment = "incorrect"
        return assessment, str(evaluation.get("reasoning", ""))[:5000]


def _error_result(reasoning: str) -> Dict[str, Any]:
    return {
        "assessment": "incorrect",
        "reasoning": reasoning,
        "scoring_method": "error",
    }


def _infra_result(reasoning: str, error_class: str) -> Dict[str, Any]:
    return {
        "assessment": INFRA_ERROR,
        "reasoning": reasoning,
        "scoring_method": "infra",
        "error_class": error_class,
    }


# ---------------------------------------------------------------------------
# Benchmark run logging helpers
# ---------------------------------------------------------------------------

def _build_benchmark_log_headers(token: str) -> Dict[str, str]:
    """Build Basic Auth headers for the benchmark logging endpoints."""
    encoded = base64.b64encode(f"token:{token}".encode()).decode()
    return {
        "Authorization": f"Basic {encoded}",
        "Content-Type": "application/json",
    }


def _log_benchmark_running(url: str, token: str, payload: Dict[str, Any], verify_ssl: bool = False) -> None:
    """POST to /timbr-server/log_benchmark/running to register a benchmark run start."""
    endpoint = f"{url.rstrip('/')}/timbr-server/log_benchmark/running"
    headers = _build_benchmark_log_headers(token)
    response = requests.post(endpoint, json=payload, headers=headers, verify=verify_ssl)
    if not response.ok:
        raise RuntimeError(
            f"Failed to log benchmark start [{response.status_code}]: {response.text}"
        )


def _log_benchmark_update_completed(url: str, token: str, run_id: str, completed: int, agent_name: str, verify_ssl: bool = False) -> None:
    """POST to /timbr-server/log_benchmark/running_update_completed to update progress."""
    endpoint = f"{url.rstrip('/')}/timbr-server/log_benchmark/running_update_completed"
    headers = _build_benchmark_log_headers(token)
    payload = {"run_id": run_id, "completed": completed, "agent_name": agent_name}
    response = requests.post(endpoint, json=payload, headers=headers, verify=verify_ssl)
    if not response.ok:
        raise RuntimeError(
            f"Failed to update benchmark progress [{response.status_code}]: {response.text}"
        )


def _log_benchmark_history(url: str, token: str, payload: Dict[str, Any], verify_ssl: bool = False) -> None:
    """POST to /timbr-server/log_benchmark/history to finalise a benchmark run."""
    endpoint = f"{url.rstrip('/')}/timbr-server/log_benchmark/history"
    headers = _build_benchmark_log_headers(token)
    response = requests.post(endpoint, json=payload, headers=headers, verify=verify_ssl)
    if not response.ok:
        raise RuntimeError(
            f"Failed to log benchmark history [{response.status_code}]: {response.text}"
        )


# ---------------------------------------------------------------------------
# run_benchmark
# ---------------------------------------------------------------------------

def run_benchmark(
    benchmark_name: str,
    queries: Optional[Union[Dict[str, Any], List[str]]] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
    ontology: Optional[str] = None,
    use_deterministic: Optional[bool] = None,
    use_llm_judge: Optional[bool] = None,
    execution: str = "full",
    number_of_iterations: int = 1,
    verify_ssl: bool = False,
    is_jwt: Optional[bool] = None,
    jwt_tenant_id: Optional[str] = None,
    llm_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run an LLM benchmark against a Timbr agent and return scored results.

    Args:
        benchmark_name: **Mandatory.** The benchmark name (looked up in ``SYS_AGENTS_BENCHMARKS``).
            The associated agent name and default questions are retrieved from this table.
        queries: Questions to evaluate.  Must follow the *questions-enhanced* format::

                {
                    "Q1": {
                        "question": "How many active policies are there?",
                        "correct_sql": "SELECT COUNT(*) FROM Policy WHERE ...",  # optional
                        "expected_answer": "42"  # optional
                    },
                    ...
                }

            When omitted the questions are read from the benchmark's ``benchmark`` field
            in ``SYS_AGENTS_BENCHMARKS`` (stored as a JSON string in the same format).

        url: Timbr server URL.  Defaults to the ``TIMBR_URL`` environment variable.
        token: Timbr authentication token.  Defaults to ``TIMBR_TOKEN``.
        ontology: Ontology / knowledge-graph name.  Defaults to
            ``TIMBR_ONTOLOGY`` / ``ONTOLOGY`` environment variable.
        use_deterministic: Deprecated and ignored. Scoring always uses the LLM judge.
        use_llm_judge: Deprecated and ignored. Scoring always uses the LLM judge.
        verify_ssl: Whether to verify SSL certificates when connecting to Timbr.
            Defaults to ``False``.
        is_jwt: Whether to use JWT authentication. Defaults to ``None``.
        jwt_tenant_id: JWT tenant ID. Defaults to ``None``.
        number_of_iterations: How many times each question is executed. Defaults to ``1``.
            When greater than 1, the benchmark checks result *consistency*: a question is
            marked ``"inconsistent"`` when different iterations produce different assessments,
            and ``consistent`` / ``iterations_detail`` fields are added to each question
            result.
        execution: Execution method. One of:

            * ``"full"`` *(default)* – run the full Timbr SQL agent (concept
              identification → SQL generation → execution → answer generation).
              When ``correct_sql`` is given it is executed too, and the LLM judge
              compares the two JSON row sets blind. Without ``correct_sql`` (or
              when it fails to execute) the judge evaluates the SQL against the
              question, and the agent's answer and rows against
              ``expected_answer`` when it is given.
            * ``"generate_sql_only"`` – use GenerateTimbrSqlChain to generate
              SQL without executing it. The LLM judge evaluates the SQL against
              the question, alongside ``correct_sql`` / ``expected_answer`` when given.

    Returns:
        A dictionary with one entry per question ID (matching the input *queries*
        keys), each containing the original question data enriched with:

        * ``generated_sql`` – SQL produced by the agent
        * ``selected_entity`` – Timbr concept chosen by the agent
        * ``selected_ontology`` – Timbr ontology selected by the agent
        * ``answer`` – natural-language answer (if the agent generates one)
        * ``timbr_reasoning_status`` – Timbr's own SQL reasoning assessment
        * ``identify_concept_reason`` – reason returned by concept identification step
        * ``generate_sql_reason`` – reason returned by SQL generation step
        * ``correct_concept`` – ``True``/``False`` if expected concept is provided, else ``None``
        * ``correct_ontology`` – ``True``/``False`` if expected ontology is provided, else ``None``
        * ``tokens_used`` – total tokens consumed for this question
        * ``duration_ms`` – time (ms) the agent / chain took to complete this
          question, averaged across iterations (each iteration's own time is in
          ``iterations_detail``). Scoring time is not included.
        * ``status`` – ``"correct"``, ``"partial"``, ``"incorrect"``, ``"inconsistent"``
          (iterations disagree), or ``"infra_error"``: the query or the judge failed for a
          reason no SQL could fix (server unreachable, timeout, no permission). An infra
          failure is retried once; ``infra_error`` questions are left out of the rates.
        * ``scoring_method`` – ``"llm_judge"``, ``"error"`` when no verdict
          was produced (no SQL, a failed query, or a judge failure), or ``"infra"``
        * ``score_reasoning`` – human-readable scoring explanation
        * ``error_class`` – only for ``infra_error``: ``"infra"`` or ``"permission"``
        * ``gold_error`` – why ``correct_sql`` failed to execute, when it did
        * ``low_evidence`` – (full execution with ``correct_sql``) ``True`` when both
          results are empty or a single 0/NULL, so a match proves little. The verdict
          is unchanged.
        * ``kb_items`` – the knowledge-base examples the agent's prompt used
          (``knowledge_base``, ``example_name``, ``question``, ``same_question``: the
          example is this benchmark question); ``None`` when unknown
        * ``pass_at_1`` / ``pass_all`` / ``flips`` – (iterations > 1) first iteration
          passed, every iteration passed, number of status changes between iterations

        A special ``"_summary"`` key contains aggregate statistics and the run
        configuration. ``correct_rate`` counts correct + partial over the questions
        that got a verdict; ``availability`` is the share that did. Also reported:
        ``infra_error_count``, ``gold_error_count``, ``low_evidence_count``,
        ``non_empty_correct_rate``, ``kb_same_question_count``,
        ``kb_same_question_correct_rate`` / ``kb_new_question_correct_rate``, and with
        iterations > 1 ``pass_at_1_rate`` / ``pass_all_rate`` / ``total_flips``. With
        ``BENCHMARK_STRICT_CORRECT_RATE=true``: ``strict_correct_count`` /
        ``strict_correct_rate`` (correct only).

    Raises:
        ValueError: If *benchmark_name* is missing, if *queries* cannot be resolved, or if
                    required connection parameters are not available.
        RuntimeError: If any benchmark logging HTTP call fails.
    """
    if not benchmark_name:
        raise ValueError("The 'benchmark_name' parameter is mandatory.")

    _valid_execution_modes = ("full", "generate_sql_only")
    if execution not in _valid_execution_modes:
        raise ValueError(
            f"Invalid execution mode '{execution}'. Must be one of: {_valid_execution_modes}."
        )

    # Build system-level conn_params for calls to timbr schema (sys_agents_options)
    thrift_host = config.thrift_host
    thrift_port = config.thrift_port

    if not thrift_host or not thrift_port:
        raise ValueError(
            "Thrift host and port are required for benchmark execution. "
            "Set THRIFT_HOST and THRIFT_PORT environment variables."
        )

    resolved_url = url or config.url
    resolved_token = token or config.token
    server_url = build_server_url(resolved_url, thrift_host, thrift_port)

    if not resolved_url:
        raise ValueError(
            "Timbr URL is required. Pass 'url' or set the TIMBR_URL environment variable."
        )
    if not resolved_token:
        raise ValueError(
            "Timbr token is required. Pass 'token' or set the TIMBR_TOKEN environment variable."
        )

    system_conn_params: Dict[str, Any] = {
        "url": resolved_url,
        "token": resolved_token,
        "ontology": "system_db",
        "verify_ssl": verify_ssl,
        "is_jwt": is_jwt if is_jwt is not None else config.is_jwt,
        "jwt_tenant_id": jwt_tenant_id if jwt_tenant_id is not None else config.jwt_tenant_id,
    }

    # ------------------------------------------------------------------
    # Resolve benchmark info
    # ------------------------------------------------------------------
    logger.info(f"Fetching benchmark info for '{benchmark_name}'…")
    benchmark_info = get_timbr_benchmark_info(benchmark_name, system_conn_params)
    agent_name: str = benchmark_info["agent_name"]

    # ------------------------------------------------------------------
    # Resolve agent options
    # ------------------------------------------------------------------
    logger.info(f"Fetching agent options for '{agent_name}'…")
    agent_options = get_timbr_agent_options(agent_name, system_conn_params)

    # ------------------------------------------------------------------
    # Resolve queries
    # ------------------------------------------------------------------
    def _load_queries_from_benchmark_info() -> Dict[str, Any]:
        """Load and normalise the full questions dict from SYS_AGENTS_BENCHMARKS."""
        raw_questions = benchmark_info.get("benchmark")
        if not raw_questions:
            raise ValueError(
                f"No 'queries' argument provided and benchmark '{benchmark_name}' has no "
                "'benchmark' (questions) field in SYS_AGENTS_BENCHMARKS."
            )
        try:
            loaded = json.loads(raw_questions)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Benchmark field 'benchmark' is not valid JSON: {exc}"
            ) from exc

        if isinstance(loaded, list):
            return {f"Q{i + 1}": {"question": q} for i, q in enumerate(loaded)}
        if isinstance(loaded, dict):
            return loaded
        raise ValueError(
            "Benchmark field 'benchmark' must be a JSON object (dict) or array (list)."
        )

    if queries is None:
        queries = _load_queries_from_benchmark_info()

    elif isinstance(queries, list):
        # List of question ID strings — load full set from DB then filter to the requested IDs.
        question_ids: List[str] = queries
        full_queries = _load_queries_from_benchmark_info()
        missing = [qid for qid in question_ids if qid not in full_queries]
        if missing:
            logger.warning(
                "The following question IDs were not found in benchmark '%s' and will be "
                "skipped: %s",
                benchmark_name,
                missing,
            )
        queries = {qid: full_queries[qid] for qid in question_ids if qid in full_queries}
        if not queries:
            raise ValueError(
                f"None of the provided question IDs exist in benchmark '{benchmark_name}'. "
                f"Requested: {question_ids}. Available: {list(full_queries.keys())}"
            )

    if not queries:
        raise ValueError("No questions to benchmark.")

    # ------------------------------------------------------------------
    # Scoring always uses the LLM judge. The old mechanism params and agent
    # options (use_deterministic_scoring / use_llm_judge_scoring) are ignored.
    # ------------------------------------------------------------------
    if use_deterministic is not None:
        _warn_deprecated_mechanism("use_deterministic")
    if use_llm_judge is not None:
        _warn_deprecated_mechanism("use_llm_judge")

    # ------------------------------------------------------------------
    # Resolve ontology and agent-level connection details
    # ------------------------------------------------------------------
    resolved_ontology = (
        ontology
        or agent_options.get("ontology")
        or config.ontology
    )

    agent_conn_params: Dict[str, Any] = {
        "url": resolved_url,
        "token": resolved_token,
        "ontology": resolved_ontology,
        "verify_ssl": verify_ssl,
        "is_jwt": is_jwt if is_jwt is not None else config.is_jwt,
        "jwt_tenant_id": jwt_tenant_id if jwt_tenant_id is not None else config.jwt_tenant_id,
    }

    # ------------------------------------------------------------------
    # Resolve LLM info (used for judge scoring and benchmark logging)
    # ------------------------------------------------------------------
    llm_type: str = agent_options.get("llm_type") or config.llm_type or ""
    llm_model: str = agent_options.get("llm_model") or config.llm_model or ""
    llm_api_key: Optional[str] = agent_options.get("llm_api_key") or config.llm_api_key

    # Runtime override: if explicit llm_params passed
    # they take precedence over agent_options and config.
    # Keys match LlmWrapper constructor: llm_type, model, api_key (+ extras like endpoint).
    _use_llm_params = bool(llm_params)
    if llm_params:
        # Extract named LlmWrapper params — pop so they don't leak into **llm_params
        llm_type    = llm_params.pop("llm_type",    None) or llm_type
        llm_model   = llm_params.pop("llm_model",   None) or llm_params.pop("model",   None) or llm_model
        llm_api_key = llm_params.pop("llm_api_key", None) or llm_params.pop("api_key", None) or llm_api_key
        # Temperature is always forced to 0 for judge / SQL generation
        llm_params.pop("temperature",     None)
        llm_params.pop("llm_temperature", None)
        # Timeout is handled separately
        llm_params.pop("llm_timeout", None)
        additional_params = llm_params.pop("llm_additional_params", None)
        if additional_params and isinstance(additional_params, dict):
            llm_params.update(additional_params)

    # ------------------------------------------------------------------
    # Build the judge LLM. It is its own wrapper, called with stateless
    # one-shot prompts, so the judge never shares the agent's context.
    # ------------------------------------------------------------------
    judge_llm = LlmWrapper(
        llm_type=llm_type,
        model=llm_model,
        api_key=llm_api_key,
        **(llm_params or {}),
    )

    # ------------------------------------------------------------------
    # Instantiate scorer and agent executor / SQL-only chain
    # ------------------------------------------------------------------
    scorer = BenchmarkScorer(conn_params=agent_conn_params, llm=judge_llm)

    agent_executor = None
    sql_chain = None

    if execution == "generate_sql_only":
        # Build an LLM for the chain (same config as the judge LLM, but a separate
        # instance so the chain and the judge never share state)
        sql_chain_llm: Optional[Any] = None
        if llm_type and llm_api_key:
            sql_chain_llm = LlmWrapper(
                llm_type=llm_type,
                model=llm_model,
                api_key=llm_api_key,
                **(llm_params or {}),
            )
        logger.info(f"Creating GenerateTimbrSqlChain for '{agent_name}'…")
        sql_chain = GenerateTimbrSqlChain(
            url=resolved_url,
            token=resolved_token,
            agent=agent_name,
            verify_ssl=verify_ssl,
            is_jwt=is_jwt,
            jwt_tenant_id=jwt_tenant_id,
            llm=sql_chain_llm,
        )
    else:
        logger.info(f"Creating Timbr SQL agent for '{agent_name}'…")
        override_llm = LlmWrapper(
            llm_type=llm_type,
            model=llm_model,
            api_key=llm_api_key,
            **llm_params,
        ) if _use_llm_params else None
        agent_executor = create_timbr_sql_agent(
            llm=override_llm,
            url=resolved_url,
            token=resolved_token,
            # ontology=resolved_ontology,
            agent=agent_name,
            # include_tags="*",
            # enable_reasoning=to_boolean(agent_options.get("enable_reasoning", config.enable_reasoning)),
            # graph_depth=to_integer(agent_options.get("graph_depth", 1)),
            verify_ssl=verify_ssl,
            is_jwt=is_jwt,
            jwt_tenant_id=jwt_tenant_id,
            generate_answer=True,
        )

    # ------------------------------------------------------------------
    # Initialise run tracking
    # ------------------------------------------------------------------
    run_id = str(uuid.uuid4())
    start_time = datetime.now()
    total_questions = len(queries)

    _log_benchmark_running(
        url=server_url,
        token=resolved_token,
        payload={
            "benchmark_name": benchmark_name,
            "agent_name": agent_name,
            "run_id": run_id,
            "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "number_of_questions": total_questions,
            "execution": execution,
            "number_of_iterations": number_of_iterations,
            "completed": 0,
        },
        verify_ssl=verify_ssl,
    )

    # ------------------------------------------------------------------
    # Benchmark loop
    # ------------------------------------------------------------------
    benchmark_results: Dict[str, Any] = copy.deepcopy(queries)
    correct_count = partial_count = incorrect_count = inconsistent_count = error_count = infra_error_count = 0
    total_tokens_used = 0
    completed_count = 0

    logger.info(
        f"Running benchmark '{benchmark_name}' on {total_questions} question(s) "
        f"[execution={execution}, iterations={number_of_iterations}]…"
    )

    for question_id, question_data in queries.items():
        question_text: str = question_data.get("question", "")
        correct_sql: Optional[str] = question_data.get("correct_sql")
        expected_answer: Optional[str] = question_data.get("expected_answer")
        expected_concept: Optional[str] = question_data.get("correct_concept")
        expected_ontology: Optional[str] = question_data.get("correct_ontology")

        logger.info(f"  [{question_id}] {question_text[:100]}…")

        # Execute correct SQL once (outside iteration loop) so the judge can compare
        # the agent's rows with the expected rows. In generate_sql_only mode we never
        # execute SQL, so skip this. On failure the judge falls back to judging SQL.
        # It runs on the question's own ontology when given; an infra failure is retried once.
        expected_rows: Optional[List[Dict[str, Any]]] = None
        expected_rows_error: Optional[str] = None
        if execution == "full" and correct_sql:
            for attempt in range(2):
                try:
                    expected_rows = timbr_http_connector.run_query(
                        query=correct_sql.replace(";", ""),
                        url=resolved_url,
                        token=resolved_token,
                        ontology=expected_ontology or resolved_ontology,
                        verify_ssl=verify_ssl,
                        is_jwt=is_jwt,
                        jwt_tenant_id=jwt_tenant_id,
                    ) or []
                    expected_rows_error = None
                    break
                except Exception as exc:
                    expected_rows = None
                    expected_rows_error = str(exc)[:500]
                    if attempt == 0 and classify_error(exc) == INFRA:
                        logger.info(f"  [{question_id}] Correct SQL hit an infra error, retrying once: {exc}")
                        continue
                    logger.warning(f"  [{question_id}] Failed to execute correct SQL: {exc}")
                    break

        # ------------------------------------------------------------------
        # Iterations inner loop
        # ------------------------------------------------------------------
        iteration_results: List[Dict[str, Any]] = []
        question_tokens_total: int = 0
        question_duration_total_ms: int = 0
        had_error_in_any_iteration = False
        last_llm_result: Dict[str, Any] = {}
        last_score_result: Dict[str, Any] = {}

        for iter_num in range(1, number_of_iterations + 1):
            iter_label = f"[{question_id}][{iter_num}/{number_of_iterations}]" if number_of_iterations > 1 else f"[{question_id}]"

            # ---- Execute via agent or SQL-only chain ----
            # Only the agent / chain call is timed: expected-SQL execution and
            # scoring are benchmark overhead, not part of answering the input.
            # An infra failure (server unreachable, timeout) is retried once.
            iter_start = perf_counter()
            for attempt in range(2):
                try:
                    if execution == "generate_sql_only":
                        raw = sql_chain.invoke({"prompt": question_text})  # type: ignore[union-attr]
                        # Normalise the chain result to the same shape as agent_executor output
                        llm_result: Dict[str, Any] = {
                            "sql": raw.get("sql"),
                            "rows": [],
                            "answer": "",
                            "ontology": raw.get("ontology") or resolved_ontology,
                            "concept": raw.get("concept"),
                            "schema": raw.get("schema"),
                            "error": raw.get("error"),
                            "reasoning_status": raw.get("reasoning_status"),
                            "identify_concept_reason": raw.get("identify_concept_reason"),
                            "generate_sql_reason": raw.get("generate_sql_reason"),
                            "usage_metadata": raw.get("generate_sql_usage_metadata") or {},
                            "chain_context": raw.get("chain_context"),
                        }
                    else:
                        llm_result = agent_executor.invoke({"input": question_text})  # type: ignore[misc]
                except Exception as exc:
                    llm_result = {"sql": None, "rows": [], "error": str(exc), "usage_metadata": {},
                                  "error_class": classify_error(exc)}
                error_class = (
                    (llm_result.get("error_class") or classify_error(llm_result.get("error")))
                    if llm_result.get("error") else None
                )
                if error_class != INFRA or attempt == 1:
                    break
                logger.info(f"  {iter_label} infra error, retrying once: {llm_result.get('error')}")
            iter_duration_ms = int((perf_counter() - iter_start) * 1000)
            question_duration_total_ms += iter_duration_ms

            if llm_result.get("error"):
                had_error_in_any_iteration = True

            generated_sql: str = llm_result.get("sql") or ""
            generated_rows: List[Dict[str, Any]] = llm_result.get("rows") or []

            # ---- Collect token usage ----
            usage_metadata = llm_result.get("usage_metadata") or {}
            iter_tokens = sum(
                v.get("total_tokens", v.get("approximate", 0))
                for v in usage_metadata.values()
                if isinstance(v, dict)
            )
            question_tokens_total += iter_tokens

            # ---- Score ----
            if error_class in NON_RETRYABLE:
                score_result = _infra_result(f"Query failed to execute: {llm_result.get('error')}"[:5000], error_class)
            else:
                for attempt in range(2):
                    score_result = scorer.score_result(
                        question=question_text,
                        generated_sql=generated_sql,
                        answer=llm_result.get("answer") or "",
                        generated_rows=generated_rows,
                        expected_sql=correct_sql,
                        expected_answer=expected_answer,
                        expected_rows=expected_rows,
                        execution_error=llm_result.get("error"),
                        execution_mode=execution,
                        expected_rows_error=expected_rows_error,
                    )
                    # The judge itself hit an infra error: retry once.
                    if score_result.get("error_class") != INFRA:
                        break

            iter_status: str = score_result["assessment"]
            iter_entry: Dict[str, Any] = {
                "iteration": iter_num,
                "generated_sql": generated_sql,
                "status": iter_status,
                "scoring_method": score_result["scoring_method"],
                "tokens_used": iter_tokens,
                "duration_ms": iter_duration_ms,
            }
            if "reasoning" in score_result:
                iter_entry["score_reasoning"] = score_result["reasoning"]
            if score_result.get("error_class"):
                iter_entry["error_class"] = score_result["error_class"]
            iteration_results.append(iter_entry)

            # The question-level fields describe the last iteration that got a verdict.
            if iter_status != INFRA_ERROR or not last_llm_result:
                last_llm_result = llm_result
                last_score_result = score_result

            logger.info(f"  {iter_label} → {iter_status.upper()}")

        # ---- Determine final status and consistency ----
        # Iterations that ended in an infra error have no verdict and are ignored.
        scored_statuses = [r["status"] for r in iteration_results if r["status"] != INFRA_ERROR]
        consistent = len(set(scored_statuses)) <= 1
        if not scored_statuses:
            result_status: str = INFRA_ERROR
            infra_error_count += 1
        elif consistent:
            result_status = scored_statuses[0]
        else:
            result_status = "inconsistent"
            inconsistent_count += 1

        if had_error_in_any_iteration:
            error_count += 1

        total_tokens_used += question_tokens_total

        # ---- Write question results ----
        selected_concept = last_llm_result.get("concept")
        selected_ontology = last_llm_result.get("ontology")
        benchmark_results[question_id]["generated_sql"] = last_llm_result.get("sql") or ""
        benchmark_results[question_id]["selected_entity"] = selected_concept or ""
        benchmark_results[question_id]["selected_ontology"] = selected_ontology or ""
        benchmark_results[question_id]["answer"] = last_llm_result.get("answer") or ""
        benchmark_results[question_id]["timbr_reasoning_status"] = last_llm_result.get("reasoning_status") or ""
        benchmark_results[question_id]["identify_concept_reason"] = last_llm_result.get("identify_concept_reason")
        benchmark_results[question_id]["generate_sql_reason"] = last_llm_result.get("generate_sql_reason")
        benchmark_results[question_id]["correct_concept"] = _matches_expected_value(expected_concept, selected_concept)
        benchmark_results[question_id]["correct_ontology"] = _matches_expected_value(expected_ontology, selected_ontology)
        benchmark_results[question_id]["tokens_used"] = question_tokens_total
        # Average across iterations; per-iteration times are in iterations_detail.
        benchmark_results[question_id]["duration_ms"] = round(question_duration_total_ms / number_of_iterations)
        benchmark_results[question_id]["status"] = result_status
        if last_llm_result.get("error"):
            benchmark_results[question_id]["error"] = last_llm_result.get("error")
        benchmark_results[question_id]["scoring_method"] = last_score_result.get("scoring_method", "error")
        if "reasoning" in last_score_result:
            benchmark_results[question_id]["score_reasoning"] = last_score_result["reasoning"]
        if result_status == INFRA_ERROR:
            benchmark_results[question_id]["error_class"] = last_score_result.get("error_class")
        if expected_rows_error:
            benchmark_results[question_id]["gold_error"] = expected_rows_error
        # Both results empty or a single 0/NULL: a match proves little. A label only;
        # the judge's verdict stands.
        if execution == "full" and expected_rows is not None and result_status != INFRA_ERROR:
            benchmark_results[question_id]["low_evidence"] = (
                _is_trivial_result(expected_rows) and _is_trivial_result(last_llm_result.get("rows"))
            )
        benchmark_results[question_id]["kb_items"] = _kb_items(last_llm_result, question_text)

        # Store per-iteration detail and consistency flag when iterations > 1
        if number_of_iterations > 1:
            benchmark_results[question_id]["iterations_detail"] = iteration_results
            benchmark_results[question_id]["consistent"] = consistent
            benchmark_results[question_id]["pass_at_1"] = bool(scored_statuses) and scored_statuses[0] in _PASSING
            benchmark_results[question_id]["pass_all"] = (
                bool(scored_statuses) and all(s in _PASSING for s in scored_statuses)
            )
            benchmark_results[question_id]["flips"] = sum(
                a != b for a, b in zip(scored_statuses, scored_statuses[1:])
            )

        if result_status == "correct":
            correct_count += 1
        elif result_status == "partial":
            partial_count += 1
        elif result_status == "incorrect":
            incorrect_count += 1
        # "inconsistent" and "infra_error" are already counted above

        completed_count += 1
        _log_benchmark_update_completed(
            url=server_url,
            token=resolved_token,
            run_id=run_id,
            completed=completed_count,
            agent_name=agent_name,
            verify_ssl=verify_ssl,
        )

        logger.info(f"  [{question_id}] FINAL → {result_status.upper()}")

    # ------------------------------------------------------------------
    # Finalise run and log history
    # ------------------------------------------------------------------
    end_time = datetime.now()
    duration_ms = int((end_time - start_time).total_seconds() * 1000)

    # Rates are over the questions that got a verdict: infra errors are reported as
    # availability, not counted as wrong answers.
    question_results = [r for r in benchmark_results.values() if isinstance(r, dict)]
    scored = [r for r in question_results if r["status"] != INFRA_ERROR]
    non_empty = [r for r in scored if not r.get("low_evidence")]
    def _kb_same(r: Dict[str, Any]) -> bool:
        return any(i["same_question"] for i in (r.get("kb_items") or []))

    kb_same = [r for r in scored if _kb_same(r)]
    kb_new = [r for r in scored if not _kb_same(r)]

    def _passing_rate(rows: List[Dict[str, Any]]) -> float:
        return _rate(sum(r["status"] in _PASSING for r in rows), len(rows))

    score_stats: Dict[str, Any] = {
        "correct_count": correct_count + partial_count,  # Count partial as correct for the summary log
        "partial_count": partial_count,
        "incorrect_count": incorrect_count,
        "inconsistent_count": inconsistent_count,
        "error_count": error_count,
        "correct_rate": _rate(correct_count + partial_count, len(scored)),
        "infra_error_count": infra_error_count,
        "availability": _rate(len(scored), total_questions),
        "gold_error_count": sum(1 for r in question_results if r.get("gold_error")),
        "low_evidence_count": sum(1 for r in scored if r.get("low_evidence")),
        "non_empty_correct_rate": _passing_rate(non_empty),
        "kb_same_question_count": len(kb_same),
        "kb_same_question_correct_rate": _passing_rate(kb_same),
        "kb_new_question_correct_rate": _passing_rate(kb_new),
    }
    if config.benchmark_strict_correct_rate:
        score_stats["strict_correct_count"] = correct_count
        score_stats["strict_correct_rate"] = _rate(correct_count, len(scored))
    if number_of_iterations > 1:
        score_stats["pass_at_1_rate"] = _rate(sum(r["pass_at_1"] for r in scored), len(scored))
        score_stats["pass_all_rate"] = _rate(sum(r["pass_all"] for r in scored), len(scored))
        score_stats["total_flips"] = sum(r["flips"] for r in question_results)

    _log_benchmark_history(
        url=server_url,
        token=resolved_token,
        payload={
            "benchmark_name": benchmark_name,
            "agent_name": agent_name,
            "run_id": run_id,
            "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": duration_ms,
            "number_of_questions": total_questions,
            **score_stats,
            "execution": execution,
            "number_of_iterations": number_of_iterations,
            "total_tokens_used": total_tokens_used,
            "langchain_timbr_version": _langchain_timbr_version,
            "llm_type": llm_type,
            "llm_model": llm_model,
            "result": benchmark_results,
        },
        verify_ssl=verify_ssl,
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    benchmark_results["_summary"] = {
        "total_questions": total_questions,
        **score_stats,
        "total_tokens_used": total_tokens_used,
        "timestamp": start_time.isoformat(),
        "duration_ms": duration_ms,
        "config": {
            "benchmark_name": benchmark_name,
            "agent_name": agent_name,
            "ontology": resolved_ontology,
            "timbr_url": resolved_url,
            "scoring_method": "llm_judge",
            "execution": execution,
            "number_of_iterations": number_of_iterations,
        },
    }

    return benchmark_results
