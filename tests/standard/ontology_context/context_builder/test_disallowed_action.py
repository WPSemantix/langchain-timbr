"""The planner names an action it isn't allowed this round.

Covers:
  - the decision procedure only describes expand_to when it is allowed
  - a bare-string ``expand_to`` parses as a one-item list
  - a disallowed action gets one structured re-prompt; a second one falls
    back to build_path (the old silent behavior, now only after a retry)
"""

from __future__ import annotations

import json

from langchain_timbr.ontology_context.context_builder import build_filtered as _bf
from langchain_timbr.ontology_context.context_builder.llm_filter import _parse_step1
from langchain_timbr.ontology_context.context_builder.metadata_config import (
    MetadataContextConfig,
)
from langchain_timbr.ontology_context.context_builder.prompts.filter_prompt import (
    _build_system_prompt,
)

from .test_action_grammar import (
    ScriptedLLM,
    _build_path_payload,
    _expand_to_payload,
    _simple_ontology,
)


class TestDecisionProcedureNarrowing:
    def test_expand_rules_only_when_expand_allowed(self):
        with_expand = _build_system_prompt(["build_path", "expand_to", "reanchor"])
        assert "emit `expand_to: [TARGET]`" in with_expand
        assert "not available this round" not in with_expand

        without = _build_system_prompt(["build_path", "reanchor"])
        assert "emit `expand_to" not in without
        assert "Never expand" not in without
        assert "`expand_to` is not available this round" in without
        # Route choice still applies once the expand budget is spent.
        assert "`## ROUTES` lists several routes" in without


class TestExpandToParsing:
    def test_bare_string_becomes_list(self):
        out = _parse_step1(json.dumps({"action": "expand_to", "expand_to": "material"}))
        assert out.expand_to == ["material"]


def _cfg():
    # Detail depth 2 covers the whole customer -> order -> product chain, so
    # the REACHABLE band is empty and expand_to is not allowed.
    return MetadataContextConfig(
        mode="dynamic", max_detail_concepts=100, metadata_context_dynamic_retry=0,
    )


_GOOD_PATH = _build_path_payload(
    selected_concepts=["customer", "order"],
    segments=[{"from": "customer", "rel": "made_order", "to": "order"}],
)


class TestDisallowedActionReprompt:
    def test_disallowed_action_is_reprompted_then_resolves(self):
        llm = ScriptedLLM([_expand_to_payload(["order"]), _GOOD_PATH])
        result = _bf.build_filtered_metadata(
            question="orders per customer", anchor="customer",
            ontology=_simple_ontology(), llm=llm, config=_cfg(), graph_depth=2,
        )
        assert result.stats["allowed_actions_history"][0] == ["build_path", "reanchor"]
        assert result.stats["disallowed_action_history"] == ["expand_to"]
        assert result.stats["resolved_by"] == "llm_paths"
        assert result.validated_paths
        assert len(llm.calls) == 2
        assert "Action `expand_to` is not allowed this round" in llm.calls[1]["user"]

    def test_second_disallowed_action_falls_back_to_build_path(self):
        llm = ScriptedLLM([_expand_to_payload(["order"]), _expand_to_payload(["order"])])
        result = _bf.build_filtered_metadata(
            question="orders per customer", anchor="customer",
            ontology=_simple_ontology(), llm=llm, config=_cfg(), graph_depth=2,
        )
        assert len(llm.calls) == 2
        assert result.stats["disallowed_action_history"] == ["expand_to"]
        assert any("defaulting to build_path" in w for w in result.warnings)
