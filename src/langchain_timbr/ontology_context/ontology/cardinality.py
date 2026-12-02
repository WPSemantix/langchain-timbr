"""Pure cardinality derivation from RelationshipMeta + source/target keys."""

from __future__ import annotations

from typing import Iterable

from .models import RelationshipMeta


def derive_cardinality(
    rel: RelationshipMeta,
    *,
    source_pks: set[str],
    target_pks: set[str],
    source_unique_keys: Iterable[set[str]] = (),
    target_unique_keys: Iterable[set[str]] = (),
) -> str:
    """Return one of 'N:M' | 'N:1' | '1:N' | '1:1' | 'unknown'.

    A side's join keys are *unique* when they equal that side's PKs or one of
    its unique keys (e.g. a code column whose statistics show no repeats).

    Rules (first match wins):
      1. is_mtm=True                       -> 'N:M'
      2. both sides' join keys unique      -> '1:1'
      3. only the target's join keys unique -> 'N:1'
      4. only the source's join keys unique -> '1:N'
      5. no evidence                       -> 'unknown'

    'unknown' is never folded into '1:N': callers treat it as a possible
    to-many hop, but it must stay distinguishable from a proven one.
    Empty join-key tuples never match (rule degrades to 'unknown').
    """
    if rel.is_mtm:
        return "N:M"
    src_keys = set(rel.source_join_keys)
    tgt_keys = set(rel.target_join_keys)
    source_match = _is_unique(src_keys, source_pks, source_unique_keys)
    target_match = _is_unique(tgt_keys, target_pks, target_unique_keys)
    if source_match and target_match:
        return "1:1"
    if target_match:
        return "N:1"
    if source_match:
        return "1:N"
    return "unknown"


def _is_unique(keys: set[str], pks: set[str], unique_keys: Iterable[set[str]]) -> bool:
    if not keys:
        return False
    return keys == pks or any(keys == set(u) for u in unique_keys)
