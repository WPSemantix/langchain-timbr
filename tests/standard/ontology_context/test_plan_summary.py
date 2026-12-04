"""summarize_build_path: deterministic M2 summary of the planner's plan.

Never raises; returns "" when there is nothing to say or input is malformed.
"""
import pytest

from langchain_timbr.ontology_context.context_builder.metadata_types import (
    PathSegment,
    SelectedPath,
    Step1Output,
    TransitivityOverride,
)
from langchain_timbr.ontology_context.context_builder.plan_summary import summarize_build_path


def _path(path_id, *concepts):
    segs = [
        PathSegment(**{"from": a, "rel": f"r_{a}_{b}", "to": b})
        for a, b in zip(concepts, concepts[1:])
    ]
    return SelectedPath(path_id=path_id, segments=segs)


P1 = _path("P1", "order", "product", "material")
P2 = _path("P2", "order", "customer")
P3 = _path("P3", "order", "shipment")


def test_single_path():
    out = summarize_build_path(
        ["orders sold in 2021 -> P1", "orders that have plastic -> P1"],
        [P1],
        properties=["order.order_date"],
    )
    assert out == (
        "Looked for **orders sold in 2021** and **orders that have plastic** "
        "(order → product → material). Relevant fields: order date."
    )


def test_multiple_paths_grouped_by_path():
    out = summarize_build_path(
        ["orders in 2021 -> P1", "products that contain plastic -> P1",
         "VIP customers -> P2", "shipped late -> P3"],
        [P1, P2, P3],
        properties=["order.order_date", "shipment.delivery_status"],
    )
    assert out == (
        "Looked for **orders in 2021** and **products that contain plastic** (order → product → material), "
        "**VIP customers** (order → customer) and **shipped late** (order → shipment). "
        "Relevant fields: order date, delivery status."
    )


def test_unknown_or_missing_path_id_shows_condition_alone():
    out = summarize_build_path(["a -> P9", "b", "c -> P1"], [P1])
    assert out == "Looked for **a**, **b** and **c** (order → product → material)."


def test_path_without_condition_is_also_followed():
    out = summarize_build_path(["a -> P1"], [P1, P2])
    assert out == "Looked for **a** (order → product → material). Also followed order → customer."


def test_rescue_paths_drop_the_mapping():
    out = summarize_build_path(["a -> P1", "b -> P2"], [P2], use_path_ids=False)
    assert out == "Looked for **a** and **b** by following order → customer."


def test_no_paths_lists_conditions_only():
    assert summarize_build_path(["a -> P1"], [], use_path_ids=False) == "Looked for **a**."


def test_duplicate_field_names_get_their_concept():
    out = summarize_build_path(["a -> P1"], [P1], properties=["order.customer_id", "shipment.customer_id"])
    assert out.endswith("Relevant fields: customer id (order), customer id (shipment).")


def test_override_line():
    out = summarize_build_path(["a -> P1"], [P1], overrides=[TransitivityOverride(rel="reports_to", target="employee", level=3)])
    assert out.endswith("Followed reports_to up to 3 levels.")


def test_dict_paths_are_accepted():
    path = {"path_id": "P1", "segments": [{"from": "a", "rel": "r", "to": "b"}]}
    assert summarize_build_path(["x -> P1"], [path]) == "Looked for **x** (a → b)."


@pytest.mark.parametrize("conditions", [None, [], "a -> P1", [None, 3, "  ", " -> P1"], {"a": 1}])
def test_no_usable_conditions_is_empty(conditions):
    assert summarize_build_path(conditions, [P1]) == ""


@pytest.mark.parametrize("paths", [None, [None], [object()], [{"segments": "bad"}], 5])
def test_malformed_paths_never_raise(paths):
    out = summarize_build_path(["a -> P1"], paths)
    assert isinstance(out, str)


def test_step1_output_accepts_any_conditions_value():
    assert Step1Output.model_validate({"conditions": "not a list"}).conditions == "not a list"
    assert Step1Output.model_validate({"conditions": ["a -> P1"]}).conditions == ["a -> P1"]
    assert Step1Output.model_validate({}).conditions is None
