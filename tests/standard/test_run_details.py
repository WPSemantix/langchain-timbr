"""Step timings and reasoning: one source (chain_context) for the caller, the trace
rows and the history ``generate_sql_reason``."""
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from langchain_timbr import GenerateTimbrSqlChain
from langchain_timbr.utils import chain_logger
from langchain_timbr.utils.chain_logger import AgentLogContext, log_chain_trace
from langchain_timbr.utils.memory import MEMORY_DISABLED
from langchain_timbr.utils.run_details import (
    combined_sql_reason,
    context_breakdown,
    context_duration,
    history_sql_reason,
    merge_breakdown,
    sql_trace_output,
    step_timings,
)

TRACE = "/timbr-server/log_agent/trace"
CONN = dict(url="http://test", token="test", ontology="test")


@pytest.fixture
def posts():
    captured = []

    def _capture(url, token, endpoint_path, payload, verify_ssl=True):
        captured.append((endpoint_path, payload))

    with patch.object(chain_logger, "_dispatch", side_effect=_capture), \
            patch("langchain_timbr.utils.memory.resolve_memory", return_value=MEMORY_DISABLED), \
            patch("langchain_timbr.kbclient.fetch_rules", return_value=None):
        yield captured


class TestCombinedReason:
    def test_all_labels(self):
        text = combined_sql_reason(
            "Looked for **orders in 2021** (order → product).",
            [
                {"step": "generate_sql", "reason": "Counts orders."},
                {"step": "generate_sql_reasoning_step_1", "reason": "Date filter ok."},
                {"step": "generate_sql_validation_regen_1", "reason": "Quoted a column."},
                {"step": "generate_sql", "reason": "Matched loosely."},
            ],
            notes=["The query was adjusted after validation."],
        )
        assert text == (
            "Scope: orders in 2021 (order → product).\n"
            "Approach: Counts orders.\n"
            "Self-review: Date filter ok.\n"
            "Refined: Quoted a column.\n"
            "Broadened search: Matched loosely.\n"
            "Note: The query was adjusted after validation."
        )

    def test_repeated_labels_are_numbered(self):
        text = combined_sql_reason(None, [
            {"step": "generate_sql", "reason": "a"},
            {"step": "generate_sql_reasoning_step_1", "reason": "b"},
            {"step": "generate_sql_reasoning_step_2", "reason": "c"},
        ])
        assert text == "Approach: a\nSelf-review 1: b\nSelf-review 2: c"

    @pytest.mark.parametrize("reasons", [None, [], [None, 3, {"step": "x"}, {"step": "unknown", "reason": "r"}], "bad"])
    def test_nothing_usable_is_none(self, reasons):
        assert combined_sql_reason(None, reasons) is None

    def test_history_reason_turns_notes_into_plain_text(self):
        from langchain_timbr.langchain.execute_timbr_query_chain import _RELAXED_RETRY_NOTE
        text = history_sql_reason({
            "generate_sql_reason": f"Counts orders.\n\n{_RELAXED_RETRY_NOTE}",
            "generate_sql_reasons": [{"step": "generate_sql", "reason": "Counts orders."}],
        })
        assert text == (
            "Approach: Counts orders.\n"
            "Note: The first query returned no rows; this result comes from a broader match."
        )

    def test_history_reason_never_raises(self):
        assert history_sql_reason(None) is None
        assert history_sql_reason({"generate_sql_reasons": "bad"}) is None


class TestTimings:
    DURATIONS = {
        "IdentifyTimbrConceptChain": 100, "memory_context": 10, "technical_context": 30,
        "metadata_context": 50, "sql_llm": 20, "reasoning": 0, "validate_sql": 5,
    }
    BREAKDOWN = {"technical": {"stats_load": 10, "topup": 5}, "metadata": {"planner": 40}}

    def test_context_counts_the_topup_once(self):
        assert context_duration(self.DURATIONS, self.BREAKDOWN) == 85
        assert context_duration(self.DURATIONS) == 90

    def test_step_timings_drop_steps_that_did_not_run(self):
        assert step_timings(self.DURATIONS, self.BREAKDOWN) == {
            "identify_concept": 100, "context": 85, "sql_llm": 20, "validate": 5,
        }

    def test_breakdown_has_a_total_per_group(self):
        assert context_breakdown(self.DURATIONS, self.BREAKDOWN) == {
            "memory": {"total": 10},
            "metadata": {"total": 50, "planner": 40},
            "technical": {"total": 30, "stats_load": 10, "topup": 5},
        }

    def test_merge_adds_numbers_and_keeps_labels(self):
        merged = merge_breakdown({}, {"metadata": {"planner": 10, "resolved_by": "a"}})
        merge_breakdown(merged, {"metadata": {"planner": 5, "resolved_by": "b"}})
        assert merged == {"metadata": {"planner": 15, "resolved_by": "b"}}

    def test_trace_output_reads_chain_context(self):
        ctx = {
            "duration": self.DURATIONS, "duration_breakdown": self.BREAKDOWN,
            "reasoning": {"build_path_reason": "plan", "generate_sql_reasons": [{"step": "generate_sql", "reason": "r"}]},
        }
        out = sql_trace_output(ctx)
        assert out["build_path_reason"] == "plan"
        assert out["timings"] == step_timings(self.DURATIONS, self.BREAKDOWN)
        assert out["breakdown"] == context_breakdown(self.DURATIONS, self.BREAKDOWN)
        assert "breakdown" not in sql_trace_output(ctx, include_breakdown=False)
        assert sql_trace_output(None) == {}


def test_trace_row_with_measured_duration_ends_at_start_plus_duration(posts):
    ctx = AgentLogContext(query_id="q", agent_name="", url="http://t", token="t", chain_type="x",
                          start_time=datetime.now(timezone.utc), prompt="p", enable_trace=True)
    started = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    log_chain_trace(ctx=ctx, chain_type="ContextBuilderStep", start_time=started, status="completed", duration_ms=2500)
    (_, row), = posts
    assert row["duration"] == 2500
    assert row["start_time"] == "2026-01-01 10:00:00"
    assert row["end_time"] == "2026-01-01 10:00:02"


def test_standalone_sql_chain_row_matches_its_chain_context(posts, mock_llm):
    generated = {
        "sql": "SELECT 1", "concept": "order", "schema": "dtimbr", "ontology": "test",
        "is_sql_valid": True, "error": None, "usage_metadata": {},
        "generate_sql_reason": "first", "build_path_reason": "Looked for **x**.",
        "generate_sql_reasons": [{"step": "generate_sql", "reason": "first"}],
        "identify_concept_chain_duration": 100, "technical_context_duration": 30,
        "metadata_context_duration": 50, "validate_sql_duration": 5, "sql_llm_duration": 20,
        "duration_breakdown": {"metadata": {"planner": 40, "resolved_by": "llm_paths"}},
    }
    chain = GenerateTimbrSqlChain(llm=mock_llm, enable_trace=True, **CONN)
    with patch("langchain_timbr.langchain.generate_timbr_sql_chain.generate_sql", return_value=generated):
        result = chain.invoke({"prompt": "q"})

    ctx = result["chain_context"]
    for key, value in (("technical_context", 30), ("metadata_context", 50), ("validate_sql", 5), ("sql_llm", 20)):
        assert ctx["duration"][key] == value
    assert ctx["reasoning"]["build_path_reason"] == "Looked for **x**."

    (row,) = [p for path, p in posts if path == TRACE]
    assert row["chain_type"] == "GenerateTimbrSqlChain"
    out = row["chain_output"]
    assert out["generate_sql_reason"] == "first"
    assert out["build_path_reason"] == ctx["reasoning"]["build_path_reason"]
    assert out["generate_sql_reasons"] == ctx["reasoning"]["generate_sql_reasons"]
    assert out["timings"] == step_timings(ctx["duration"], ctx["duration_breakdown"])
    assert out["breakdown"]["metadata"] == {"total": 50, "planner": 40, "resolved_by": "llm_paths"}


class TestTimingHooks:
    def test_technical_context_reports_phases_only_on_a_fresh_run(self):
        from langchain_timbr import technical_context as tc

        columns = [{"name": "category", "type": "string"}]
        with patch.object(tc, "load_column_statistics", return_value={}):
            with tc.technical_context_scope():
                first, second = {}, {}
                tc.build_technical_context("q", columns, "dtimbr", "c", {}, timings=first)
                tc.build_technical_context("q", columns, "dtimbr", "c", {}, timings=second)
        assert set(first) == {"stats_load", "extraction", "matching", "assembly"}
        assert second == {}  # memoized: nothing new was spent

    def test_memory_reports_its_parts(self):
        from langchain_timbr.utils import memory

        timings = {}
        with patch.object(memory.config, "enable_knowledge_base", False), \
                patch.object(memory, "fetch_conversation_history", return_value=[{"message_id": "m", "question": "q"}]), \
                patch.object(memory, "classify_follow_up", return_value=None):
            memory.resolve_memory(llm=None, conn_params={}, conversation_id="c", prompt="q",
                                  enable_memory=True, memory_window_size=3, timings=timings)
        assert set(timings) == {"history_fetch", "classify"}


def test_a_confirmed_self_review_keeps_its_explanation():
    """Reasoning that keeps the SQL still records why it is correct (explainability)."""
    from langchain_timbr.utils import timbr_llm_utils as u

    verdict = {"evaluation": {"assessment": "correct", "reasoning": "Groups by category as asked."},
               "apx_token_count": 1, "usage_metadata": {}}
    reasons = [{"step": "generate_sql", "reason": "Counts per category."}]
    with patch.object(u, "get_generate_sql_prompt_template", return_value=None), \
            patch.object(u, "_evaluate_sql_enable_reasoning", return_value=verdict):
        sql, reason, _, status = u.handle_generate_sql_reasoning(
            sql_query="SELECT 1", question="q", llm=None, conn_params={}, schema="dtimbr", concept="c",
            concept_metadata={}, include_tags=False, exclude_properties=[], db_is_case_sensitive=False,
            max_limit=10, reasoning_steps=1, note="", graph_depth=1, usage_metadata={}, timeout=10,
            debug=False, generate_sql_reason="Counts per category.", generate_sql_reasons=reasons,
        )
    assert (sql, status) == ("SELECT 1", "correct")
    assert reasons[-1] == {"step": "generate_sql_reasoning_step_1", "reason": "Groups by category as asked."}
    assert combined_sql_reason(None, reasons) == (
        "Approach: Counts per category.\nSelf-review: Groups by category as asked.")
