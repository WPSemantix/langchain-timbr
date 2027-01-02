"""Ranked loop-free routes revealed by ``expand_to``.

One ``expand_to`` used to reveal a single chain: whichever shortest path the
BFS reached first. Among equal-length routes that was decided by edge order,
not meaning, and longer alternatives were never shown. This module finds up
to ``ROUTES_PER_TARGET`` loop-free routes from the anchor to each expanded
target (and up to ``ROUTES_PER_PAIR`` between every two expanded targets),
ranks them, and renders them as ``## ROUTES`` lines the planner can copy into
``build_path`` segments.

Ranking, best first:
  1. fewest steps — extra steps usually change what the route means;
  2. most relationship / intermediate-concept names matching the question;
  3. fewest proven to-many steps (``1:N`` / ``N:M``) — they multiply rows,
     but a question can need them, so they only break ties (the cardinality
     is on every rendered step for the planner to weigh);
  4. the rendered text, so the order is the same on every run.

Every search is bounded: length by ``max_graph_depth`` and by the shortest
route plus ``ROUTE_SLACK`` (longer detours, mostly through hub concepts, are
noise and were what made dense searches slow), candidates per target,
dequeued partial routes per search, and the number of target pairs. The
callers record every cap that cuts something in stats and warnings.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .edge_index import EdgeIndex
from .metadata_types import EdgeMeta


ROUTES_PER_TARGET = 5
ROUTES_PER_PAIR = 3
# Routes collected (shortest first) before ranking picks the top ones.
_CANDIDATES_PER_SEARCH = 25
# Partial routes dequeued per search — a circuit breaker for dense hubs.
_SEARCH_STEP_CAP = 5000
# Target pairs searched per render (expand_to may name several targets).
PAIR_CAP = 10
# Steps a route may exceed the shortest one by — the validator's own slack.
ROUTE_SLACK = 2

_TO_MANY = frozenset({"1:N", "N:M"})

Route = Tuple[EdgeMeta, ...]


def build_adjacency(concepts: Iterable[str], edge_index: EdgeIndex) -> Dict[str, List[EdgeMeta]]:
    """Outbound edges between ``concepts``, self-references dropped.

    Reads ``EdgeIndex`` (bulk lookups, no SQL), so concepts at the BFS
    frontier contribute their edges too.
    """
    allowed = set(concepts)
    return {
        c: [
            e for e in edge_index.outbound_edges(c)
            if e.to_concept in allowed and e.to_concept != c
        ]
        for c in allowed
    }


def find_routes(
    source: str,
    target: str,
    adjacency: Dict[str, List[EdgeMeta]],
    *,
    max_len: int,
    limit: int,
    question_hit: Optional[Callable[[str], bool]] = None,
) -> Tuple[List[Route], bool]:
    """Up to ``limit`` ranked loop-free routes ``source -> target``.

    Returns ``(routes, capped)``; ``capped`` is True when the step cap stopped
    the search before it ran out of candidates.
    """
    if source == target or max_len <= 0:
        return [], False
    candidates, capped = _shortest_first(source, target, adjacency, max_len)
    candidates.sort(key=lambda r: _rank_key(r, question_hit))
    return candidates[:limit], capped


def format_route(label: str, route: Sequence[EdgeMeta]) -> str:
    """``R1: a -[rel, N:1]-> b -[rel2*3, 1:N]-> c``."""
    from .subgraph import _format_rel_token

    parts = [route[0].from_concept]
    for e in route:
        parts.append(f"-[{_format_rel_token(e)}, {e.cardinality}]-> {e.to_concept}")
    return f"{label}: " + " ".join(parts)


def route_concepts(route: Sequence[EdgeMeta]) -> List[str]:
    return [route[0].from_concept, *(e.to_concept for e in route)]


def _shortest_first(
    source: str,
    target: str,
    adjacency: Dict[str, List[EdgeMeta]],
    max_len: int,
) -> Tuple[List[Route], bool]:
    """Loop-free routes in non-decreasing length, pruned by the distance left
    to ``target`` so the search never grows a route that cannot arrive."""
    remaining = _distances_to(target, adjacency, max_len)
    if source not in remaining:
        return [], False
    max_len = min(max_len, remaining[source] + ROUTE_SLACK)
    found: List[Route] = []
    queue = deque([(source, (), frozenset([source]))])
    steps = 0
    while queue:
        steps += 1
        if steps > _SEARCH_STEP_CAP:
            return found, True
        node, route, seen = queue.popleft()
        for e in adjacency.get(node, ()):
            nxt = e.to_concept
            if nxt in seen:
                continue
            extended = route + (e,)
            if nxt == target:
                found.append(extended)
                if len(found) >= _CANDIDATES_PER_SEARCH:
                    return found, False
            elif len(extended) + remaining.get(nxt, max_len + 1) <= max_len:
                queue.append((nxt, extended, seen | {nxt}))
    return found, False


def _distances_to(target: str, adjacency: Dict[str, List[EdgeMeta]], max_len: int) -> Dict[str, int]:
    """Fewest steps from each concept to ``target`` (up to ``max_len``)."""
    incoming: Dict[str, Set[str]] = {}
    for src, edges in adjacency.items():
        for e in edges:
            incoming.setdefault(e.to_concept, set()).add(src)
    dist = {target: 0}
    frontier = [target]
    for d in range(1, max_len + 1):
        nxt: List[str] = []
        for c in frontier:
            for p in incoming.get(c, ()):
                if p not in dist:
                    dist[p] = d
                    nxt.append(p)
        if not nxt:
            break
        frontier = nxt
    return dist


def _rank_key(route: Route, question_hit: Optional[Callable[[str], bool]]):
    fan_out = sum(1 for e in route if e.cardinality in _TO_MANY)
    hits = 0
    if question_hit is not None:
        names = {e.relationship_name for e in route}
        names.update(e.to_concept for e in route[:-1])  # intermediates only
        hits = sum(1 for n in names if question_hit(n))
    return (len(route), -hits, fan_out, format_route("", route))


def question_matcher(question: str) -> Callable[[str], bool]:
    """``name -> bool``: does the question mention this name? Same trigram
    matcher and thresholds as the ``question matches:`` lines."""
    from ... import config, trigram

    q_tri = trigram.to_trigram_set(question or "")
    q_padded = trigram.pad_question(question or "")
    thr = config.identify_concept_context_trigram_threshold
    floor = config.identify_concept_context_trigram_floor

    def _hit(name: str) -> bool:
        norm = " ".join(trigram.to_tokens(name))
        return trigram.matches(norm, trigram.to_trigram_set(name), q_padded, q_tri, thr, floor)

    return _hit


__all__ = [
    "PAIR_CAP",
    "ROUTES_PER_PAIR",
    "ROUTES_PER_TARGET",
    "build_adjacency",
    "find_routes",
    "format_route",
    "question_matcher",
    "route_concepts",
]
