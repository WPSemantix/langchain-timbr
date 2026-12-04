"""Deterministic, user-facing summary of the planner's ``build_path`` plan.

Built only from the planner's own words (its ``conditions``, which restate the
user's question) and the ontology's names as-is (concepts joined by arrows,
property names with ``_`` shown as spaces). It never builds sentences from
relationship names, so it reads correctly for any ontology.

Safe by contract: any unexpected input yields ``""`` — never an exception.
"""
from typing import Any, List, Optional


def _get(obj: Any, name: str, alias: Optional[str] = None) -> Any:
    if isinstance(obj, dict):
        value = obj.get(name)
        return obj.get(alias) if value is None and alias else value
    return getattr(obj, name, None)


def _path_chain(path: Any) -> str:
    """``order → product → material`` for one linear path, or "" when unusable."""
    concepts: List[str] = []
    for seg in _get(path, "segments") or []:
        src = _get(seg, "from_concept", "from")
        dst = _get(seg, "to_concept", "to")
        if not concepts and src:
            concepts.append(str(src))
        if dst:
            concepts.append(str(dst))
    return " → ".join(concepts) if len(concepts) > 1 else ""


def _join(items: List[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _bold(text: str) -> str:
    return f"**{text}**"


def _parse_conditions(conditions: Any) -> List[tuple]:
    """``[(text, path_id_or_None), ...]`` with blanks and repeats dropped."""
    if not isinstance(conditions, list):
        return []
    out, seen = [], set()
    for raw in conditions:
        if not isinstance(raw, str):
            continue
        text, path_id = raw, None
        if "->" in raw:
            text, path_id = raw.rsplit("->", 1)
            path_id = path_id.strip() or None
        text = text.strip()
        if text and text not in seen:
            seen.add(text)
            out.append((text, path_id))
    return out


def _field_names(properties: Any) -> List[str]:
    """``order.order_date`` → ``order date``; the concept is added only when two
    fields share a name."""
    if not isinstance(properties, list):
        return []
    pairs = []
    for prop in properties:
        if not isinstance(prop, str) or not prop.strip():
            continue
        concept, _, name = prop.strip().rpartition(".")
        pairs.append((concept, name.replace("_", " ").strip()))
    counts: dict = {}
    for _, name in pairs:
        counts[name] = counts.get(name, 0) + 1
    out: List[str] = []
    for concept, name in pairs:
        label = f"{name} ({concept})" if counts[name] > 1 and concept else name
        if name and label not in out:
            out.append(label)
    return out


def summarize_build_path(
    conditions: Any,
    paths: Any,
    properties: Any = None,
    overrides: Any = None,
    use_path_ids: bool = True,
) -> str:
    """One-sentence summary of a ``build_path`` plan (format "M2").

    ``paths`` are the paths actually used. ``use_path_ids`` is False when they
    are not the planner's own (a rescue), so the planner's condition → path
    mapping no longer applies: conditions are listed, then the paths.
    Returns "" when there are no conditions or anything fails.
    """
    try:
        parsed = _parse_conditions(conditions)
        if not parsed:
            return ""

        chains: dict = {}
        for path in paths or []:
            chain = _path_chain(path)
            if chain:
                chains[str(_get(path, "path_id") or len(chains))] = chain

        if use_path_ids:
            groups: dict = {}
            for i, (text, path_id) in enumerate(parsed):
                key = path_id if path_id in chains else ("_", i)
                groups.setdefault(key, []).append(_bold(text))
            parts = [
                _join(texts) + (f" ({chains[key]})" if key in chains else "")
                for key, texts in groups.items()
            ]
            sentence = f"Looked for {_join(parts)}."
            unused = list(dict.fromkeys(c for pid, c in chains.items() if pid not in groups))
            if unused:
                sentence += f" Also followed {_join(unused)}."
        else:
            used = list(dict.fromkeys(chains.values()))
            sentence = f"Looked for {_join([_bold(t) for t, _ in parsed])}"
            sentence += f" by following {_join(used)}." if used else "."

        fields = _field_names(properties)
        if fields:
            sentence += f" Relevant fields: {', '.join(fields)}."

        for ov in overrides or []:
            rel, level = _get(ov, "rel"), _get(ov, "level")
            if rel and isinstance(level, int):
                sentence += f" Followed {rel} up to {level} levels."
        return sentence
    except Exception:
        return ""
