"""Which concept columns the statistics prove unique (cardinality evidence).

Used by ``Ontology.cardinality_of`` to label a lookup on a unique non-PK code
(e.g. ``term_code``) N:1 instead of 'unknown'. One batched statistics read for
every candidate column, done once per ontology version by the caller.

A column is unique only when it is backed by exactly ONE mapping and its row
shows ``distinct_count == non_null_count > 0``. Timbr may compute
``distinct_count`` with an approximate function, so on large tables the two
rarely match exactly; the column then stays unproven ('unknown'), which is the
safe side. A union of mappings never proves uniqueness (values may repeat
across mappings).
"""

from __future__ import annotations

from typing import Optional

from .config import StatisticsLoaderConfig
from .inheritance import build_descendants_map
from .mapping_resolver import resolve_concept_mappings
from .ontology_cache import load_concept_mappings, load_ontology_concepts
from .stats_fetcher import fetch_stats_for_mappings


def load_unique_columns(
    candidates: dict[str, set[str]],
    conn_params: dict,
    config: Optional[StatisticsLoaderConfig] = None,
) -> set[tuple[str, str]]:
    """Return the ``(concept, column)`` pairs from ``candidates`` proven unique."""
    if not candidates:
        return set()
    config = config or StatisticsLoaderConfig()
    ontology = load_ontology_concepts(conn_params=conn_params)
    mappings_by_concept = load_concept_mappings(conn_params=conn_params)
    descendants = build_descendants_map(ontology, max_depth=config.inheritance_max_depth)

    mapping_of: dict[str, str] = {}
    for concept in candidates:
        if concept not in ontology:
            continue
        mapping_set = resolve_concept_mappings(
            concept=concept, ontology=ontology, mappings_by_concept=mappings_by_concept,
            descendants=descendants, config=config,
        )
        if len(mapping_set.mappings) == 1:
            mapping_of[concept] = mapping_set.mappings[0].mapping_name
    if not mapping_of:
        return set()

    columns = {col for cols in candidates.values() for col in cols}
    # No shared StatsCache: these rows are parsed without column types, and
    # must not replace the typed rows the technical context caches.
    rows = fetch_stats_for_mappings(
        mapping_names=set(mapping_of.values()), conn_params=conn_params,
        columns_type_map={col: "" for col in columns}, config=config, cache=None,
        include_properties=sorted(columns),
    )
    by_key: dict[tuple[str, str], list] = {}
    for row in rows:
        by_key.setdefault((row.target_name, row.property_name), []).append(row)

    unique: set[tuple[str, str]] = set()
    for concept, mapping_name in mapping_of.items():
        for col in candidates[concept]:
            matches = by_key.get((mapping_name, col), [])
            if len(matches) == 1 and 0 < matches[0].distinct_count == matches[0].non_null_count:
                unique.add((concept, col))
    return unique
