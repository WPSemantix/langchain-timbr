"""RunHandle: status events a caller can poll, and a cooperative cancel.

Cancel is checked only at checkpoints between steps: a running LLM call or query
is never interrupted. A cancelled run is recorded as one ``cancelled`` trace row
(the chain that was running) and a ``cancelled`` history row, and returns the
existing ``error`` field set to "Cancelled by user".
"""
import json
from unittest.mock import patch

import pytest

from langchain_timbr import ExecuteTimbrQueryChain, create_timbr_sql_agent
from langchain_timbr.utils import chain_logger, run_control
from langchain_timbr.utils.chain_logger import determine_status
from langchain_timbr.utils.memory import MEMORY_DISABLED
from langchain_timbr.utils.run_control import CANCELLED_ERROR, RunCancelled, RunHandle

TRACE = "/timbr-server/log_agent/trace"
HISTORY = "/timbr-server/log_agent/history"
CONN = dict(url="http://test", token="test", ontology="test")
GEN_SQL = "langchain_timbr.langchain.execute_timbr_query_chain.generate_sql"
RUN_QUERY = "langchain_timbr.langchain.execute_timbr_query_chain.run_query"


@pytest.fixture
def posts():
    captured = []

    def _capture(url, token, endpoint_path, payload, verify_ssl=True):
        captured.append((endpoint_path, payload))

    with patch.object(chain_logger, "_dispatch", side_effect=_capture), \
            patch("langchain_timbr.utils.memory.resolve_memory", return_value=MEMORY_DISABLED), \
            patch("langchain_timbr.kbclient.fetch_rules", return_value=None):
        yield captured


def _of(posts, endpoint):
    return [payload for path, payload in posts if path == endpoint]


def _stages(handle):
    return [e["stage"] for e in handle.snapshot()["events"]]


def _generated(**extra):
    return {
        "sql": "SELECT 1", "concept": "order", "schema": "dtimbr", "ontology": "test",
        "is_sql_valid": True, "error": None, "usage_metadata": {},
        "generate_sql_reasons": [{"step": "generate_sql", "reason": "first"}],
        "generate_sql_reason": "first", **extra,
    }


class TestRunHandle:
    def test_no_handle_is_a_noop(self):
        run_control.emit("x")
        run_control.checkpoint("x")
        assert run_control.current() is None

    def test_events_and_cancel(self):
        handle = RunHandle()
        token = run_control.bind(handle)
        try:
            run_control.checkpoint("generate_sql", {"build_path_reason": "r"})
            assert handle.status == "generate_sql"
            handle.cancel()
            with pytest.raises(RunCancelled):
                run_control.checkpoint("execute_query")
        finally:
            run_control.unbind(token)
        assert _stages(handle) == ["generate_sql", "cancelled"]
        assert handle.snapshot()["events"][0]["detail"] == {"build_path_reason": "r"}
        assert run_control.current() is None

    def test_events_are_capped(self):
        handle = RunHandle()
        for i in range(run_control._MAX_EVENTS + 10):
            handle.emit(f"s{i}")
        events = handle.snapshot()["events"]
        assert len(events) == run_control._MAX_EVENTS
        assert events[-1]["stage"] == f"s{run_control._MAX_EVENTS + 9}"

    def test_nested_bind_of_the_same_handle_keeps_the_outer_binding(self):
        handle = RunHandle()
        outer = run_control.bind(handle)
        assert run_control.bind(handle) is None
        run_control.unbind(outer)
        assert _stages(handle) == ["done"]

    def test_bind_ignores_non_handles(self):
        assert run_control.bind({"not": "a handle"}) is None


class TestExecuteChain:
    def test_success_emits_stages_and_done(self, posts, mock_llm):
        handle = RunHandle()
        chain = ExecuteTimbrQueryChain(llm=mock_llm, **CONN)
        with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, return_value=[{"n": 1}]):
            result = chain.invoke({"prompt": "q", "run_handle": handle})
        assert result["error"] is None
        assert _stages(handle) == ["started", "execute_query", "done"]

    def test_cancel_stops_at_the_next_checkpoint(self, posts, mock_llm):
        handle = RunHandle()

        def _generate_then_cancel(*args, **kwargs):
            handle.cancel()  # the caller cancels while SQL is being generated
            return _generated()

        chain = ExecuteTimbrQueryChain(llm=mock_llm, enable_trace=True, **CONN)
        with patch(GEN_SQL, side_effect=_generate_then_cancel), patch(RUN_QUERY) as run_query:
            with pytest.raises(RunCancelled):
                chain.invoke({"prompt": "q", "run_handle": handle})

        run_query.assert_not_called()
        assert _stages(handle)[-1] == "cancelled"
        (trace,) = _of(posts, TRACE)
        assert trace["status"] == "cancelled"
        assert trace["chain_type"] == "ExecuteTimbrQueryChain"
        (history,) = _of(posts, HISTORY)
        assert history["status"] == "cancelled"
        assert history["error"] == CANCELLED_ERROR


class TestAgent:
    def test_cancel_returns_the_error_and_logs_once(self, posts, mock_llm):
        handle = RunHandle()

        def _generate_then_cancel(*args, **kwargs):
            handle.cancel()
            return _generated()

        agent = create_timbr_sql_agent(llm=mock_llm, enable_trace=True, generate_answer=True, **CONN)
        with patch(GEN_SQL, side_effect=_generate_then_cancel), patch(RUN_QUERY) as run_query:
            result = agent.invoke({"input": "q", "run_handle": handle})

        run_query.assert_not_called()
        assert result["error"] == CANCELLED_ERROR
        assert _stages(handle)[0] == "started" and _stages(handle)[-1] == "cancelled"
        # One cancelled trace row: the chain that was running when the cancel was seen.
        traces = _of(posts, TRACE)
        assert [t["status"] for t in traces] == ["cancelled"]
        assert traces[0]["chain_type"] == "ExecuteTimbrQueryChain"
        (history,) = _of(posts, HISTORY)
        assert history["status"] == "cancelled"

    def test_cancel_before_answer(self, posts, mock_llm):
        handle = RunHandle()

        def _run_then_cancel(*args, **kwargs):
            handle.cancel()  # cancelled while the query runs: the answer step must not start
            return [{"n": 1}]

        agent = create_timbr_sql_agent(llm=mock_llm, enable_trace=True, generate_answer=True, **CONN)
        with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, side_effect=_run_then_cancel), \
                patch("langchain_timbr.langchain.generate_answer_chain.answer_question") as answer:
            result = agent.invoke({"input": "q", "run_handle": handle})

        answer.assert_not_called()
        assert result["error"] == CANCELLED_ERROR
        assert [t["chain_type"] for t in _of(posts, TRACE) if t["status"] == "cancelled"] == ["GenerateAnswerChain"]

    @pytest.mark.asyncio
    async def test_ainvoke_supports_the_handle(self, posts, mock_llm):
        handle = RunHandle()
        agent = create_timbr_sql_agent(llm=mock_llm, generate_answer=False, **CONN)
        with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, return_value=[{"n": 1}]):
            result = await agent.ainvoke({"input": "q", "run_handle": handle})
        assert result["error"] is None
        assert _stages(handle) == ["started", "execute_query", "done"]

    def test_without_a_handle_nothing_changes(self, posts, mock_llm):
        agent = create_timbr_sql_agent(llm=mock_llm, generate_answer=False, **CONN)
        with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, return_value=[{"n": 1}]):
            result = agent.invoke({"input": "q"})
        assert result["error"] is None
        assert run_control.current() is None


class TestHistory:
    def test_cancelled_status(self):
        assert determine_status(None, CANCELLED_ERROR) == "cancelled"
        assert determine_status(None, f"Error executing the chain: {CANCELLED_ERROR}") == "cancelled"

    def test_history_gets_all_reasoning_and_the_trace_matches_chain_context(self, posts, mock_llm):
        reasons = [
            {"step": "generate_sql", "reason": "first"},
            {"step": "generate_sql_reasoning_step_1", "reason": "checked"},
        ]
        generated = _generated(
            build_path_reason="Looked for **x** (a → b).", generate_sql_reasons=reasons,
            sql_llm_duration=20, technical_context_duration=30, metadata_context_duration=50,
            duration_breakdown={"technical": {"stats_load": 10, "topup": 5}, "metadata": {"planner": 40}},
        )
        chain = ExecuteTimbrQueryChain(llm=mock_llm, enable_sql_history=True, enable_trace=True, **CONN)
        with patch(GEN_SQL, return_value=generated), patch(RUN_QUERY, return_value=[{"n": 1}]):
            result = chain.invoke({"prompt": "q"})
        ctx = result["chain_context"]
        assert ctx["reasoning"]["build_path_reason"] == "Looked for **x** (a → b)."
        assert ctx["reasoning"]["generate_sql_reasons"] == reasons  # unchanged for the caller
        assert ctx["duration"]["sql_llm"] == 20
        assert ctx["duration_breakdown"]["technical"] == {"stats_load": 10, "topup": 5}

        (history,) = _of(posts, HISTORY)
        assert history["generate_sql_reason"] == "Scope: x (a → b).\nApproach: first\nSelf-review: checked"
        assert history["generate_sql_reasons"] == reasons
        assert json.loads(history.get("additional_options", "{}")) == {}

        traces = {t["chain_type"]: t for t in _of(posts, TRACE)}
        execute = traces["ExecuteTimbrQueryChain"]
        assert execute["is_sql_valid"] is True
        assert execute["chain_output"]["build_path_reason"] == ctx["reasoning"]["build_path_reason"]
        assert execute["chain_output"]["timings"]["sql_llm"] == 20
        assert "breakdown" not in execute["chain_output"]  # carried by ContextBuilderStep
        context = traces["ContextBuilderStep"]
        # The top-up runs inside the metadata builder: 30 + 50 - 5, not 80.
        assert context["duration"] == 75
        assert context["chain_output"]["breakdown"]["metadata"] == {"total": 50, "planner": 40}
        assert context["chain_output"]["technical_context_duration"] == 30


class TestGenerateSqlStages:
    """The real generate_sql emits its stages and stops at a checkpoint."""

    def _run(self, handle, on_generate=None):
        from langchain_timbr.utils import timbr_llm_utils as u

        def _llm_sql(**kwargs):
            if on_generate:
                on_generate()
            return {"sql": "SELECT 1", "generate_sql_reason": "why", "error": None,
                    "apx_token_count": 1, "usage_metadata": {}}

        def _context(**kwargs):
            kwargs["status_sink"]["build_path_reason"] = "Looked for **x**."
            return {}

        concept_res = {"concept": "order", "schema": "dtimbr", "concept_metadata": {},
                       "identify_concept_reason": "orders", "usage_metadata": {}, "duration_ms": 1}
        token = run_control.bind(handle)
        try:
            with patch.object(u, "determine_concept", return_value=concept_res), \
                    patch.object(u, "get_generate_sql_prompt_template", return_value=None), \
                    patch.object(u, "_build_sql_generation_context", side_effect=_context), \
                    patch.object(u, "_generate_sql_with_llm", side_effect=_llm_sql):
                return u.generate_sql(question="q", llm=None, conn_params={"ontology": "test"}, concept=None,
                                      should_validate_sql=False, enable_reasoning=False)
        finally:
            run_control.unbind(token)

    def test_stages_and_reasons(self):
        handle = RunHandle()
        result = self._run(handle)
        assert result["build_path_reason"] == "Looked for **x**."
        events = handle.snapshot()["events"]
        assert [e["stage"] for e in events] == ["identify_concept", "build_context", "generate_sql", "done"]
        assert events[1]["detail"] == {"concept": "order", "identify_concept_reason": "orders"}
        assert events[2]["detail"] == {"build_path_reason": "Looked for **x**."}

    def test_generate_sql_keeps_its_decorators(self):
        from langchain_timbr.utils import timbr_llm_utils as u
        assert u.generate_sql.__name__ == "generate_sql"
        assert u._event_detail(a=None, b="") is None


def test_the_handle_carries_the_runs_query_id(posts, mock_llm):
    from langchain_timbr import RunHandle as Exported
    assert Exported is RunHandle

    handle = RunHandle()
    assert handle.snapshot()["query_id"] is None
    agent = create_timbr_sql_agent(llm=mock_llm, enable_trace=True, generate_answer=False, **CONN)
    with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, return_value=[{"n": 1}]):
        result = agent.invoke({"input": "q", "run_handle": handle})
    assert handle.query_id and handle.snapshot()["query_id"] == handle.query_id
    assert result.get("query_id") == handle.query_id
    assert {t["query_id"] for t in _of(posts, TRACE)} == {handle.query_id}


class TestCopilotReviewFixes:
    """PR #93 review: every chain stops at its own checkpoint, the handle agrees
    with the result, and its query_id matches what was logged."""

    def test_a_cancel_after_the_last_checkpoint_does_not_rewrite_the_outcome(self, posts, mock_llm):
        handle = RunHandle()

        def _run_then_cancel(*args, **kwargs):
            handle.cancel()  # too late: no checkpoint follows the final query
            return [{"n": 1}]

        agent = create_timbr_sql_agent(llm=mock_llm, generate_answer=False, enable_sql_history=True, **CONN)
        with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, side_effect=_run_then_cancel):
            result = agent.invoke({"input": "q", "run_handle": handle})
        assert result["error"] is None
        assert handle.status == "done"
        (history,) = _of(posts, HISTORY)
        assert history["status"] == "completed"
        # The handle's id is the one the history row was written under.
        assert handle.query_id == history["query_id"] == result["query_id"]

    def test_identify_chain_stops_before_the_llm(self, posts, mock_llm):
        from langchain_timbr import IdentifyTimbrConceptChain
        handle = RunHandle()
        handle.cancel()
        chain = IdentifyTimbrConceptChain(llm=mock_llm, enable_trace=True, **CONN)
        with patch("langchain_timbr.langchain.identify_concept_chain.determine_concept") as determine:
            with pytest.raises(RunCancelled):
                chain.invoke({"prompt": "q", "run_handle": handle})
        determine.assert_not_called()
        assert [t["status"] for t in _of(posts, TRACE)] == ["cancelled"]

    def test_validate_chain_stops_before_the_database(self, posts, mock_llm):
        from langchain_timbr import ValidateTimbrSqlChain
        handle = RunHandle()
        handle.cancel()
        chain = ValidateTimbrSqlChain(llm=mock_llm, **CONN)
        with patch("langchain_timbr.langchain.validate_timbr_sql_chain.validate_sql") as validate:
            with pytest.raises(RunCancelled):
                chain.invoke({"sql": "SELECT 1", "prompt": "q", "run_handle": handle})
        validate.assert_not_called()


class TestLangGraph:
    """The handle is attached around graph.invoke, never put in the graph state:
    a checkpointer cannot serialize it."""

    def _graph(self, node):
        from typing import Any, TypedDict
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.graph import END, START, StateGraph

        class State(TypedDict, total=False):
            prompt: str
            sql: str
            rows: Any

        graph = StateGraph(State)
        graph.add_node("execute", node)
        graph.add_edge(START, "execute")
        graph.add_edge("execute", END)
        return graph.compile(checkpointer=MemorySaver())

    def _node(self, mock_llm):
        from langchain_timbr import ExecuteSemanticQueryNode
        node = ExecuteSemanticQueryNode(llm=mock_llm, **CONN)
        return lambda state: {k: v for k, v in node.run(state).items() if k in ("sql", "rows")}

    def test_checkpointed_graph_runs_with_an_attached_handle(self, posts, mock_llm):
        from langchain_timbr import attach
        handle = RunHandle()
        graph = self._graph(self._node(mock_llm))
        with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, return_value=[{"n": 1}]):
            with attach(handle):
                out = graph.invoke({"prompt": "q"}, {"configurable": {"thread_id": "t1"}})
        assert out["rows"] == [{"n": 1}]
        assert _stages(handle) == ["started", "execute_query", "done"]

    def test_cancel_stops_the_graph(self, posts, mock_llm):
        from langchain_timbr import attach
        handle = RunHandle()

        def _generate_then_cancel(*args, **kwargs):
            handle.cancel()
            return _generated()

        graph = self._graph(self._node(mock_llm))
        with patch(GEN_SQL, side_effect=_generate_then_cancel), patch(RUN_QUERY) as run_query:
            with pytest.raises(RunCancelled):
                with attach(handle):
                    graph.invoke({"prompt": "q"}, {"configurable": {"thread_id": "t2"}})
        run_query.assert_not_called()
        assert _stages(handle)[-1] == "cancelled"
        assert run_control.current() is None

    def test_a_returned_error_ends_the_attached_run_as_error(self, posts, mock_llm):
        from langchain_timbr import attach
        handle = RunHandle()
        chain = ExecuteTimbrQueryChain(llm=mock_llm, **CONN)
        with patch(GEN_SQL, return_value=_generated(sql=None, error="no concept")):
            with attach(handle):
                result = chain.invoke({"prompt": "q"})
        assert result["error"]
        assert handle.status == "error"

    def test_a_later_success_clears_an_earlier_error(self, posts, mock_llm):
        from langchain_timbr import attach
        handle = RunHandle()
        chain = ExecuteTimbrQueryChain(llm=mock_llm, **CONN)
        with attach(handle):
            with patch(GEN_SQL, return_value=_generated(sql=None, error="no concept")):
                chain.invoke({"prompt": "q"})
            with patch(GEN_SQL, return_value=_generated()), patch(RUN_QUERY, return_value=[{"n": 1}]):
                chain.invoke({"prompt": "q"})
        assert handle.status == "done"
