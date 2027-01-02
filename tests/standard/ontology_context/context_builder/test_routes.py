"""Ranked routes revealed by expand_to, and the hop budget that follows them.

Covers:
  - ``find_routes``: loop-free, ranked (length, question match,
    to-many steps, text), step cap reported
  - orchestrator: a long route the planner was shown after expand_to is
    accepted (the bug: it was rejected against the detail-depth budget)
  - orchestrator: without expand_to the budget stays at the detail depth
  - orchestrator: alternative routes and routes between expanded targets
    are rendered in ``## ROUTES``
"""

from __future__ import annotations

import json

from langchain_timbr.ontology_context.context_builder import build_filtered as _bf
from langchain_timbr.ontology_context.context_builder import routes as _routes
from langchain_timbr.ontology_context.context_builder.metadata_config import (
    MetadataContextConfig,
)
from langchain_timbr.ontology_context.context_builder.metadata_types import EdgeMeta
from langchain_timbr.ontology_context.ontology.graph import Ontology

from .test_action_grammar import (
    FakeClient,
    ScriptedLLM,
    _build_path_payload,
    _expand_to_payload,
    _row,
)


def _e(src, rel, dst, card="N:1"):
    return EdgeMeta(
        from_concept=src, relationship_name=rel, to_concept=dst,
        transitivity=1, is_mtm=False, is_inverse=False, cardinality=card,
        description=None, is_self_ref=False,
    )


def _adj(*edges):
    out = {}
    for e in edges:
        out.setdefault(e.from_concept, []).append(e)
        out.setdefault(e.to_concept, [])
    return out


def _names(route):
    return [e.relationship_name for e in route]


class TestFindRoutes:
    def test_returns_alternatives_shortest_first(self):
        adj = _adj(
            _e("a", "ab", "b"), _e("b", "bt", "t"),
            _e("a", "ac", "c"), _e("c", "cd", "d"), _e("d", "dt", "t"),
        )
        routes, capped = _routes.find_routes("a", "t", adj, max_len=5, limit=5)
        assert not capped
        assert [_names(r) for r in routes] == [["ab", "bt"], ["ac", "cd", "dt"]]

    def test_routes_never_revisit_a_concept(self):
        # b -> a loops back; a route through it would revisit a.
        adj = _adj(_e("a", "ab", "b"), _e("b", "ba", "a"), _e("b", "bt", "t"))
        routes, _ = _routes.find_routes("a", "t", adj, max_len=5, limit=5)
        assert [_names(r) for r in routes] == [["ab", "bt"]]

    def test_shorter_route_ranks_first_even_with_fan_out(self):
        adj = _adj(
            _e("a", "many", "b", card="1:N"), _e("b", "bt", "t"),
            _e("a", "ac", "c"), _e("c", "cd", "d"), _e("d", "dt", "t"),
        )
        routes, _ = _routes.find_routes("a", "t", adj, max_len=5, limit=5)
        assert _names(routes[0]) == ["many", "bt"]
        assert _names(routes[1]) == ["ac", "cd", "dt"]

    def test_fan_out_breaks_ties_after_question_match(self):
        adj = _adj(
            _e("a", "many", "b", card="1:N"), _e("b", "bt", "t"),
            _e("a", "ac", "c"), _e("c", "ct", "t"),
        )
        # Same length, no match: the route without a to-many step wins.
        routes, _ = _routes.find_routes("a", "t", adj, max_len=3, limit=5)
        assert _names(routes[0]) == ["ac", "ct"]
        # A question match outranks cardinality.
        routes, _ = _routes.find_routes(
            "a", "t", adj, max_len=3, limit=5, question_hit=lambda n: n == "b",
        )
        assert _names(routes[0]) == ["many", "bt"]

    def test_question_match_breaks_length_ties(self):
        adj = _adj(
            _e("a", "owned_by", "owner"), _e("owner", "is_op", "t"),
            _e("a", "in_network", "network"), _e("network", "run_by", "t"),
        )
        routes, _ = _routes.find_routes(
            "a", "t", adj, max_len=3, limit=5,
            question_hit=lambda name: name == "owner",
        )
        assert _names(routes[0]) == ["owned_by", "is_op"]

    def test_respects_max_len_and_limit(self):
        adj = _adj(
            _e("a", "ab", "b"), _e("b", "bt", "t"),
            _e("a", "ac", "c"), _e("c", "cd", "d"), _e("d", "dt", "t"),
        )
        routes, _ = _routes.find_routes("a", "t", adj, max_len=2, limit=5)
        assert [_names(r) for r in routes] == [["ab", "bt"]]
        routes, _ = _routes.find_routes("a", "t", adj, max_len=5, limit=1)
        assert len(routes) == 1

    def test_detours_beyond_slack_are_dropped(self):
        # Direct edge (1 step) and a 4-step detour: 4 > 1 + ROUTE_SLACK.
        adj = _adj(
            _e("a", "at", "t"),
            _e("a", "ab", "b"), _e("b", "bc", "c"), _e("c", "cd", "d"), _e("d", "dt", "t"),
        )
        routes, _ = _routes.find_routes("a", "t", adj, max_len=10, limit=5)
        assert [_names(r) for r in routes] == [["at"]]

    def test_step_cap_is_reported(self, monkeypatch):
        monkeypatch.setattr(_routes, "_SEARCH_STEP_CAP", 1)
        adj = _adj(_e("a", "ab", "b"), _e("b", "bc", "c"), _e("c", "ct", "t"))
        routes, capped = _routes.find_routes("a", "t", adj, max_len=5, limit=5)
        assert capped
        assert routes == []

    def test_format_route(self):
        line = _routes.format_route("R1", (_e("a", "ab", "b"), _e("b", "bt", "t", card="1:N")))
        assert line == "R1: a -[ab, N:1]-> b -[bt, 1:N]-> t"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _cfg(max_graph_depth):
    return MetadataContextConfig(
        mode="dynamic",
        max_graph_depth=max_graph_depth,
        metadata_context_dynamic_retry=0,
        max_detail_concepts=100,
        metadata_context_filter_max_tokens=100_000,
        metadata_context_filter_max_tokens_hard_ceiling=200_000,
    )


def _chain_ontology(length):
    """c0 -> c1 -> ... -> c<length>, one relationship per step."""
    concepts = {
        f"c{i}": [_row(f"to_c{i + 1}[c{i + 1}].x")] for i in range(length)
    }
    concepts[f"c{length}"] = []
    return Ontology(FakeClient(concepts))


def _chain_segments(length):
    return [
        {"from": f"c{i}", "rel": f"to_c{i + 1}", "to": f"c{i + 1}"}
        for i in range(length)
    ]


class TestHopBudgetFollowsRoutes:
    def test_long_route_after_expand_is_accepted(self):
        llm = ScriptedLLM([
            _expand_to_payload(["c6"]),
            _build_path_payload(selected_concepts=["c6"], segments=_chain_segments(6)),
        ])
        result = _bf.build_filtered_metadata(
            question="which c6 for each c0", anchor="c0",
            ontology=_chain_ontology(6), llm=llm, config=_cfg(6), graph_depth=1,
        )
        assert result.stats["action_history"] == ["expand_to", "build_path"]
        assert result.stats["first_pass_valid"] is True
        assert result.stats["resolved_by"] == "llm_paths"
        round2 = llm.calls[1]["user"]
        assert "## ROUTES" in round2
        assert "R1: c0 -[to_c1, " in round2

    def test_budget_stays_at_detail_depth_without_expand(self):
        llm = ScriptedLLM([
            _build_path_payload(selected_concepts=["c5"], segments=_chain_segments(5)),
        ])
        result = _bf.build_filtered_metadata(
            question="which c5 for each c0", anchor="c0",
            ontology=_chain_ontology(6), llm=llm, config=_cfg(6), graph_depth=1,
        )
        # 5 steps > detail depth 1 + 2 slack: still rejected.
        assert result.stats["first_pass_valid"] is False
        assert "## ROUTES" not in llm.calls[0]["user"]


class TestRoutesRendering:
    def test_alternative_routes_are_listed(self):
        # Two 3-step routes from a to t; t sits beyond the detail band.
        ontology = Ontology(FakeClient({
            "a": [_row("to_b[b].x"), _row("to_c[c].x")],
            "b": [_row("b_to_d[d].x")],
            "c": [_row("c_to_e[e].x")],
            "d": [_row("d_to_t[t].x")],
            "e": [_row("e_to_t[t].x")],
            "t": [],
        }))
        llm = ScriptedLLM([
            _expand_to_payload(["t"]),
            _build_path_payload(selected_concepts=["t"], segments=[
                {"from": "a", "rel": "to_c", "to": "c"},
                {"from": "c", "rel": "c_to_e", "to": "e"},
                {"from": "e", "rel": "e_to_t", "to": "t"},
            ]),
        ])
        result = _bf.build_filtered_metadata(
            question="t for each a", anchor="a",
            ontology=ontology, llm=llm, config=_cfg(4), graph_depth=1,
        )
        round2 = llm.calls[1]["user"]
        assert "to t:" in round2
        assert "-[to_b, " in round2 and "-[to_c, " in round2
        assert "R2: " in round2
        # The second-ranked route is as usable as the first.
        assert result.stats["resolved_by"] == "llm_paths"
        assert result.stats["expand_route_searches"][0]["shown"] == 2

    def test_routes_between_expanded_targets(self):
        # x and y are both far from a, but one step from each other.
        ontology = Ontology(FakeClient({
            "a": [_row("to_b[b].x")],
            "b": [_row("to_c[c].x")],
            "c": [_row("to_x[x].x"), _row("to_d[d].x")],
            "d": [_row("to_y[y].x")],
            "x": [_row("x_to_y[y].x")],
            "y": [],
        }))
        llm = ScriptedLLM([
            _expand_to_payload(["x", "y"]),
            _build_path_payload(selected_concepts=["y"], segments=[
                {"from": "a", "rel": "to_b", "to": "b"},
                {"from": "b", "rel": "to_c", "to": "c"},
                {"from": "c", "rel": "to_x", "to": "x"},
                {"from": "x", "rel": "x_to_y", "to": "y"},
            ]),
        ])
        result = _bf.build_filtered_metadata(
            question="x and y for each a", anchor="a",
            ontology=ontology, llm=llm, config=_cfg(5), graph_depth=1,
        )
        round2 = llm.calls[1]["user"]
        assert "between x and y:" in round2
        assert "R1: x -[x_to_y, " in round2
        assert result.stats["resolved_by"] == "llm_paths"


class TestReanchorToExpandedConcept:
    def test_reanchor_accepts_concept_opened_by_expand(self):
        # c4 is neither in the detail band (depth 1) nor in REACHABLE after
        # the expand: it is a MINIMAL block on the route to c6.
        llm = ScriptedLLM([
            _expand_to_payload(["c6"]),
            json.dumps({"action": "reanchor", "reanchor_to": "c4"}),
            _build_path_payload(selected_concepts=["c6"], segments=[
                {"from": "c4", "rel": "to_c5", "to": "c5"},
                {"from": "c5", "rel": "to_c6", "to": "c6"},
            ]),
        ])
        result = _bf.build_filtered_metadata(
            question="which c6 for each c4", anchor="c0",
            ontology=_chain_ontology(6), llm=llm, config=_cfg(6), graph_depth=1,
        )
        assert result.stats["action_history"] == ["expand_to", "reanchor", "build_path"]
        assert result.stats["reanchor_history"] == [{"from": "c0", "to": "c4"}]
        assert not any("reanchor: invalid target" in w for w in result.warnings)

    def test_reanchor_still_rejects_unknown_name(self):
        llm = ScriptedLLM([
            _expand_to_payload(["c6"]),
            json.dumps({"action": "reanchor", "reanchor_to": "nowhere"}),
        ])
        result = _bf.build_filtered_metadata(
            question="q", anchor="c0",
            ontology=_chain_ontology(6), llm=llm, config=_cfg(6), graph_depth=1,
        )
        assert result.stats["reanchor_history"] == []
        assert any("reanchor: invalid target 'nowhere'" in w for w in result.warnings)


class TestRankedRescueAfterExpand:
    def test_rescue_uses_routes_at_the_revealed_depth(self, monkeypatch):
        # The planner's path is invalid (wrong relationship); retries are off,
        # so the rescue runs. After the expand it must find the 6-step route
        # without the depth-first walk.
        monkeypatch.setattr(_bf, "_bfs_paths_for_concepts", lambda **_: (_ for _ in ()).throw(
            AssertionError("depth-first rescue must not run after expand_to")))
        llm = ScriptedLLM([
            _expand_to_payload(["c6"]),
            _build_path_payload(selected_concepts=["c6"], segments=[
                {"from": "c0", "rel": "no_such_rel", "to": "c6"},
            ]),
        ])
        result = _bf.build_filtered_metadata(
            question="which c6 for each c0", anchor="c0",
            ontology=_chain_ontology(6), llm=llm, config=_cfg(6), graph_depth=1,
        )
        assert result.stats["resolved_by"] == "bfs_selected_concepts"
        assert [len(p.segments) for p in result.validated_paths] == [6]
