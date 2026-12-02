"""Ontology graph — version-keyed lazy cache over concept describe output.

A single Ontology instance should be shared per (conn_params) tuple. The version
check itself is *not* throttled here: it delegates to the client, and the real
client routes it through the shared probe in ``utils.timbr_utils``, which holds
the only throttle (env: CACHE_TIMEOUT, default 120s). Keeping two throttles —
one here and one there — would compound them, so a version change could take up
to twice the window to be noticed.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

from ...config import filtered_cache_size, metadata_prefetch_workers
from .cardinality import derive_cardinality
from .models import ConceptMetadata, RelationshipLookupEntry, RelationshipMeta
from .parser import parse_describe_output

logger = logging.getLogger(__name__)


def _split_csv(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = str(value).split(",")
    return [s.strip() for s in items if s and str(s).strip()]


def _normalize_transitivity(value) -> int:
    """Coerce sys_concept_relationships.transitivity to a positive hop count.

    The column uses ``-1`` for "default" — taken literally it makes every edge
    look different from the describe-derived one, which reports 1.
    """
    try:
        depth = int(value)
    except (TypeError, ValueError):
        return 1
    return 1 if depth <= 0 else depth


def _to_bool(value) -> bool:
    """Coerce timbr bool-ish values (1/0, '1'/'0', True/False, 'true'/'false') to bool."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    return s in ("1", "true", "t", "yes", "y")


class Ontology:
    """Lazy, version-keyed concept-metadata cache.

    The constructor takes any client exposing the three required methods. Use
    the module-level factory (see Plan 3's get_shared_ontology) to share one
    Ontology per connection rather than instantiating directly in consumers.
    """

    def __init__(self, client, version_id: str | None = None):
        self._client = client
        # The version this instance belongs to. It never changes: an Ontology is
        # built for one version and is *replaced* when that moves (see
        # shared.get_shared_ontology), rather than emptying itself in place while
        # other threads are reading it.
        self._version_id: str | None = version_id
        # Single-flight for the lazy lookup build. Without it, a fresh instance
        # is handed to every in-flight thread at once and each one runs its own
        # sys_concept_relationships + sys_ontology fetch.
        self._build_lock = threading.Lock()
        self._cache: dict[str, ConceptMetadata] = {}
        # Concepts whose describe output failed to parse. Without this, a single
        # malformed concept costs a fresh `describe concept` round-trip on every
        # lookup — callers such as edge_index.outbound_edges swallow the error and
        # ask again for each relationship pointing at it. Cleared with _cache.
        self._failed: dict[str, Exception] = {}
        self._rel_lookup: dict[tuple[str, str], RelationshipLookupEntry] | None = None
        # The same entries indexed by owning concept, so assembling a concept's
        # edge set is a dict hit rather than a scan of every relationship in the
        # ontology. Built together with _rel_lookup; both are read-only after.
        self._rel_by_concept: dict[str, dict[str, RelationshipLookupEntry]] | None = None
        # Memoized outbound_relationships() results — inheritance expansion runs
        # once per concept, not once per BFS visit and again per cardinality call.
        self._outbound_rels: dict[str, dict[str, RelationshipMeta]] = {}
        # concept_name -> tuple of parent concepts (root-to-direct order trimmed
        # below). Populated lazily alongside _rel_lookup. Empty tuple means
        # "no inheritance info" (either not in sys_ontology or the column is
        # blank for that concept).
        self._inheritance_lookup: dict[str, tuple[str, ...]] | None = None
        # concept_name -> tuple of its *directly declared* primary-key property
        # names, from sys_ontology.primary_keys. Blank for a concept whose PK is
        # inherited, which is why ``_pks_of`` walks the inheritance chain rather
        # than reading this directly. Populated in the same pass as
        # _inheritance_lookup — one sys_ontology fetch serves both.
        self._pk_lookup: dict[str, tuple[str, ...]] | None = None
        # concept_name -> description from sys_ontology.description (blank ones
        # omitted). Same fetch as the two lookups above.
        self._description_lookup: dict[str, str] | None = None
        # Side cache for Plan 2 filtered-metadata results (Step 0+1 outputs).
        # Keyed by an arbitrary tuple (question, anchor, graph_depth, ...) chosen
        # by the caller. Invalidated together with concept cache on version change.
        # One entry per distinct question (~12 KB), so a worker that runs for
        # days without an ontology change needs a size bound as well: LRU, capped
        # at ``filtered_cache_size`` (env TIMBR_FILTERED_CACHE_SIZE).
        self._filtered_cache: "OrderedDict[tuple, object]" = OrderedDict()
        # Statistics-proven unique join columns (cardinality evidence), loaded
        # once on first cardinality_of. See _unique_columns.
        self._unique_cols: dict[str, set[str]] | None = None
        self._unique_lock = threading.Lock()

    # ---- public API --------------------------------------------------------

    @property
    def version_id(self) -> str | None:
        """The version this instance was built for, without triggering a build.

        ``get_shared_ontology`` compares against this to decide whether the
        instance is still current, so it must not do any work.
        """
        return self._version_id

    def show_version(self) -> str:
        self._ensure_version()
        return self._version_id or "unknown"

    def get_concept_metadata(self, name: str) -> ConceptMetadata:
        self._ensure_version()
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        failure = self._failed.get(name)
        if failure is not None:
            # Same error the first attempt raised, without re-querying. The
            # traceback is reset so repeated raises can't accumulate frames.
            raise failure.with_traceback(None)
        try:
            rows = self._client.describe_concept(name)
            # Look up the inheritance chain BEFORE parsing so the parser can
            # fall back through parent concepts when resolving relationship
            # metadata (a relationship declared on ``organization`` must be
            # found when parsing ``company`` so its is_mtm / join-key signal
            # flows through to cardinality derivation).
            chain = (self._inheritance_lookup or {}).get(name, ())
            meta = parse_describe_output(
                name, rows,
                relationship_meta_lookup=self._rel_lookup,
                inheritance_chain=chain,
            )
        except Exception as exc:
            self._failed[name] = exc
            raise
        # Also surface the chain and description on ConceptMetadata for
        # downstream callers (the parser itself doesn't set these fields — kept
        # separate so the parser stays independent of sys_ontology fetching).
        description = (self._description_lookup or {}).get(name)
        if chain or description:
            from dataclasses import replace
            meta = replace(
                meta,
                inheritance_chain=chain or meta.inheritance_chain,
                description=description or meta.description,
            )
        self._cache[name] = meta
        return meta

    def prefetch(self, names, *, max_workers: int | None = None) -> None:
        """Warm the concept-metadata cache for ``names`` concurrently.

        ``describe concept`` is one HTTP round-trip per concept and a single
        subgraph walk needs dozens of them, strictly one after another. Callers
        that already know which concepts they are about to need can issue them
        as a few parallel waves instead.

        Best-effort and side-effect-free from the caller's point of view: a
        concept that fails to describe or parse is recorded exactly as a normal
        lookup would record it, and the error surfaces when that concept is
        actually requested. Never raises.
        """
        self._ensure_version()
        pending = [
            n for n in dict.fromkeys(names)
            if n and n not in self._cache and n not in self._failed
        ]
        if not pending:
            return

        workers = metadata_prefetch_workers if max_workers is None else max_workers
        if workers <= 1 or len(pending) == 1:
            for name in pending:
                self._prefetch_one(name)
            return

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(
            max_workers=min(workers, len(pending)),
            thread_name_prefix="timbr-describe",
        ) as pool:
            list(pool.map(self._prefetch_one, pending))

    def _prefetch_one(self, name: str) -> None:
        try:
            self.get_concept_metadata(name)
        except Exception:
            # Recorded in self._failed by get_concept_metadata; re-raised when
            # the concept is genuinely requested.
            pass

    def inheritance_chain_of(self, concept: str) -> tuple[str, ...]:
        """Return the cached inheritance chain for ``concept``.

        Direct accessor for callers (e.g. the concept-centric serializer) that
        need inheritance info for concepts they haven't fetched yet via
        get_concept_metadata. Returns empty tuple when the concept has no
        inheritance entry.
        """
        self._ensure_version()
        return (self._inheritance_lookup or {}).get(concept, ())

    def description_of(self, concept: str) -> str | None:
        """Return ``concept``'s description from ``sys_ontology``, or None.

        No describe call, so callers can read it for concepts they never fetch
        (the planner's nearby list).
        """
        self._ensure_version()
        return (self._description_lookup or {}).get(concept)

    def subconcepts_of(self, concept: str) -> list[str]:
        """Return concept names whose inheritance_chain contains ``concept``.

        Used by the serializer to emit the per-concept ``sub-types:`` line.
        Excludes ``concept`` itself.
        Result is lex-sorted for deterministic output.
        """
        self._ensure_version()
        out = [
            c for c, chain in (self._inheritance_lookup or {}).items()
            if c != concept and concept in chain
        ]
        return sorted(out)

    def pks_of(self, concept: str) -> set[str]:
        """Return ``concept``'s effective primary-key property names.

        Read from ``sys_ontology.primary_keys`` (fetched once per version), not
        from ``describe concept`` — so this costs no round-trip. The column holds
        only *directly declared* keys and is blank for a concept that inherits
        its PK, so fall through the inheritance chain and take the first
        non-empty entry: a child's own keys override its parent's.

        Returns an empty set for a concept with no entry anywhere in the chain.
        ``derive_cardinality`` then reports that relationship as 'unknown'
        rather than raising.
        """
        self._ensure_version()
        own = (self._pk_lookup or {}).get(concept)
        if own:
            return set(own)
        for parent in (self._inheritance_lookup or {}).get(concept, ()):
            inherited = (self._pk_lookup or {}).get(parent)
            if inherited:
                return set(inherited)
        return set()

    def relationship_description(self, from_concept: str, rel_name: str) -> str:
        """Return the relationship's description, or ``''``.

        Reads ``_rel_lookup`` (sys_concept_relationships) directly. This is the
        *only* source of relationship descriptions — ``parse_describe_output``
        populates ``RelationshipMeta.description`` from exactly this lookup, so
        describing the concept to reach it is a round-trip for a value already
        in memory.

        Falls through the inheritance chain the same way the parser does, so a
        relationship declared on a parent resolves for the child.
        """
        self._ensure_version()
        lookup = self._rel_lookup or {}
        entry = lookup.get((from_concept, rel_name))
        if entry is None:
            for parent in (self._inheritance_lookup or {}).get(from_concept, ()):
                entry = lookup.get((parent, rel_name))
                if entry is not None:
                    break
        if entry is None:
            return ""
        return entry.description or ""

    def outbound_relationships(self, concept: str) -> dict[str, RelationshipMeta]:
        """Return ``concept``'s outbound relationships without describing it.

        Built from ``sys_concept_relationships`` (one fetch per ontology
        version) expanded through the inheritance chain: ancestors first, then
        the concept's own entries, so a child overriding an inherited
        relationship wins. This is the whole edge set the BFS needs — target,
        transitivity, is_mtm, is_inverse and description all live in those rows.

        ``additional_properties`` and ``target_properties`` are left empty: they
        exist only in describe output, and no edge consumer reads them. Use
        ``get_concept_metadata`` when you need the full picture.

        A row that cannot be turned into a relationship is skipped rather than
        allowed to abort the concept — one malformed definition must never cost
        a concept its other relationships.
        """
        self._ensure_version()
        cached = self._outbound_rels.get(concept)
        if cached is not None:
            return cached
        by_concept = self._rel_by_concept or {}
        chain = (self._inheritance_lookup or {}).get(concept, ())
        out: dict[str, RelationshipMeta] = {}
        for source in (*reversed(chain), concept):
            for rel_name, entry in by_concept.get(source, {}).items():
                try:
                    if not entry.target_concept:
                        continue
                    out[rel_name] = RelationshipMeta(
                        name=rel_name,
                        target_concept=entry.target_concept,
                        transitivity=entry.transitivity,
                        is_mtm=entry.is_mtm,
                        is_inverse=entry.is_inverse,
                        description=entry.description,
                        source_join_keys=entry.source_join_keys,
                        target_join_keys=entry.target_join_keys,
                        additional_properties=(),
                        target_properties=(),
                    )
                except Exception:
                    continue
        self._outbound_rels[concept] = out
        return out

    def cardinality_of(self, concept: str, relationship_name: str) -> str:
        """Return one of 'N:M' | 'N:1' | '1:N' | '1:1' | 'unknown' for the relationship.

        Describes nothing: the relationship comes from
        ``outbound_relationships`` and both primary-key sets from ``pks_of``,
        all served by the two bulk fetches done once per ontology version.
        Raises KeyError if the relationship is not present on the source concept.
        """
        rels = self.outbound_relationships(concept)
        rel = rels.get(relationship_name)
        if rel is None:
            raise KeyError(
                f"Relationship {relationship_name!r} not found on concept {concept!r}"
            )
        unique = self._unique_columns()
        return derive_cardinality(
            rel,
            source_pks=self.pks_of(concept),
            target_pks=self.pks_of(rel.target_concept),
            source_unique_keys=[{c} for c in unique.get(concept, ())],
            target_unique_keys=[{c} for c in unique.get(rel.target_concept, ())],
        )

    def _unique_columns(self) -> dict[str, set[str]]:
        """Non-PK single join columns the statistics prove unique, per concept.

        One batched statistics read per ontology version (this instance), so a
        relationship's label never depends on what an earlier question happened
        to load. Any failure means "no evidence": the relationship stays
        'unknown', never wrongly N:1.
        """
        if self._unique_cols is not None:
            return self._unique_cols
        with self._unique_lock:
            if self._unique_cols is None:
                self._unique_cols = self._load_unique_columns()
        return self._unique_cols

    def _load_unique_columns(self) -> dict[str, set[str]]:
        conn_params = getattr(self._client, "conn_params", None)
        if not isinstance(conn_params, dict):
            return {}
        candidates: dict[str, set[str]] = {}
        for source, rels in (self._rel_by_concept or {}).items():
            for entry in rels.values():
                if entry.is_mtm or not entry.target_concept:
                    continue
                for side, keys in ((source, entry.source_join_keys),
                                   (entry.target_concept, entry.target_join_keys)):
                    if len(keys) == 1 and set(keys) != self.pks_of(side):
                        candidates.setdefault(side, set()).add(keys[0])
        try:
            from ...technical_context.statistics_loader.uniqueness import load_unique_columns
            pairs = load_unique_columns(candidates, conn_params)
        except Exception as exc:
            logger.warning("Column uniqueness from statistics unavailable: %s", exc)
            return {}
        out: dict[str, set[str]] = {}
        for concept, col in pairs:
            out.setdefault(concept, set()).add(col)
        return out

    def invalidate(self) -> None:
        """Force a fresh version check + relationship-lookup rebuild on next call."""
        self._version_id = None
        self._cache.clear()
        self._rel_lookup = None
        self._rel_by_concept = None
        self._outbound_rels.clear()
        self._unique_cols = None
        self._inheritance_lookup = None
        self._pk_lookup = None
        self._description_lookup = None
        self._filtered_cache.clear()

    # ---- side cache for Plan 2 filtered-metadata results -------------------

    def get_filtered_cache(self, key: tuple):
        """Return a previously-stored filtered-metadata result, or None."""
        value = self._filtered_cache.get(key)
        if value is not None:
            self._filtered_cache.move_to_end(key)
        return value

    def set_filtered_cache(self, key: tuple, value) -> None:
        """Store a filtered-metadata result.

        Evicted on ontology version change, and least-recently-used first once
        the cache holds more than ``filtered_cache_size`` questions.
        """
        self._filtered_cache[key] = value
        self._filtered_cache.move_to_end(key)
        while len(self._filtered_cache) > filtered_cache_size:
            self._filtered_cache.popitem(last=False)

    # ---- internals ---------------------------------------------------------

    def _ensure_version(self) -> None:
        """Build the lazy lookups on first use.

        No version check happens here any more. This instance belongs to one
        version and never invalidates itself: when the version moves, the whole
        instance is replaced in ``shared.get_shared_ontology``. A thread already
        holding this object therefore finishes its request against a consistent
        generation, instead of watching its caches emptied underneath it — which
        could hand ``parse_describe_output`` a half-built relationship lookup and
        cache the degraded result.

        The build is single-flighted: on a fresh instance every in-flight thread
        arrives here at once, and without the lock each would run its own
        ``sys_concept_relationships`` and ``sys_ontology`` fetch.
        """
        if self._rel_lookup is not None and self._inheritance_lookup is not None:
            return
        with self._build_lock:
            if self._rel_lookup is None:
                self._rel_lookup = self._build_rel_lookup()
                by_concept: dict[str, dict[str, RelationshipLookupEntry]] = {}
                for (owner, rel_name), entry in self._rel_lookup.items():
                    by_concept.setdefault(owner, {})[rel_name] = entry
                self._rel_by_concept = by_concept
            if self._inheritance_lookup is None:
                self._inheritance_lookup, self._pk_lookup, self._description_lookup = (
                    self._build_ontology_lookups()
                )

    def _build_rel_lookup(self) -> dict[tuple[str, str], RelationshipLookupEntry]:
        rows = self._client.fetch_relationships_meta() or []
        lookup: dict[tuple[str, str], RelationshipLookupEntry] = {}
        for r in rows:
            concept = r.get("concept")
            rel_name = r.get("relationship_name")
            if not concept or not rel_name:
                continue
            description_raw = r.get("description")
            description = (
                str(description_raw).strip() or None
                if description_raw is not None
                else None
            )
            target = r.get("target_concept")
            lookup[(concept, rel_name)] = RelationshipLookupEntry(
                is_mtm=_to_bool(r.get("is_mtm")),
                is_inverse=_to_bool(r.get("is_inverse")),
                description=description,
                source_join_keys=tuple(_split_csv(r.get("source_properties"))),
                target_join_keys=tuple(_split_csv(r.get("target_properties"))),
                target_concept=str(target) if target else None,
                transitivity=_normalize_transitivity(r.get("transitivity")),
            )
        return lookup

    def _build_ontology_lookups(
        self,
    ) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], dict[str, str]]:
        """Fetch ``sys_ontology`` once per ontology version.

        Returns ``(inheritance_lookup, pk_lookup, description_lookup)``:

        - ``{concept_name: (parent_1, parent_2, ..., 'thing')}`` — the parent
          chain as timbr emits it (typically root-direction ordered, ending at
          ``thing``). Concepts with a blank chain are omitted, so callers can
          treat "absent" and "no inheritance info" identically.
        - ``{concept_name: (pk_prop, ...)}`` — the concept's *directly declared*
          primary keys. Blank for a concept that inherits its PK; ``_pks_of``
          resolves that by walking the chain above.
        - ``{concept_name: description}`` — blank descriptions omitted.

        All come from the same row set: one fetch, not three.

        Tolerates the absence of ``fetch_inheritance_meta`` on the client —
        in that case, returns empty dicts (inheritance section in the
        serializer will degrade to ``(none)``).
        """
        fetcher = getattr(self._client, "fetch_inheritance_meta", None)
        if fetcher is None:
            return {}, {}, {}
        try:
            rows = fetcher() or []
        except Exception:
            return {}, {}, {}
        out: dict[str, tuple[str, ...]] = {}
        pks: dict[str, tuple[str, ...]] = {}
        descriptions: dict[str, str] = {}
        for r in rows:
            concept = r.get("concept")
            if not concept:
                continue
            chain = tuple(_split_csv(r.get("inheritance")))
            if chain:
                out[concept] = chain
            pks[concept] = tuple(_split_csv(r.get("primary_keys")))
            description = str(r.get("description") or "").strip()
            if description:
                descriptions[concept] = description
        return out, pks, descriptions
