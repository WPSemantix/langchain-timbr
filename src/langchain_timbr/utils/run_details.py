"""Step timings and reasoning of one SQL generation, shaped for the logs.

One source for both places that report them, so they always agree:
  - ``chain_context["duration"]`` / ``["duration_breakdown"]`` / ``["reasoning"]``
    returned to the caller, and
  - the chain-trace ``chain_output`` and the history ``generate_sql_reason``.

Everything here is best effort: a malformed input yields an empty value, never
an exception.
"""
from typing import Any, Dict, Optional

# Sub-step timings, by context builder. Values are milliseconds.
BREAKDOWN_GROUPS = ("memory", "metadata", "technical")
_GROUP_TOTAL_KEY = {
    "memory": "memory_context",
    "metadata": "metadata_context",
    "technical": "technical_context",
}

# History ``generate_sql_reason`` labels (business-facing, plain text).
_STEP_LABELS = (
    ("generate_sql_reasoning_step_", "Self-review"),
    ("generate_sql_validation_regen_", "Refined"),
)


def add_ms(sink: Optional[dict], key: str, ms: Any) -> None:
    """``sink[key] += ms`` (no-op without a sink or a number)."""
    if sink is None or not isinstance(ms, (int, float)):
        return
    sink[key] = int(sink.get(key, 0) or 0) + int(ms)


def add_breakdown(sink: Optional[dict], group: str, values: Optional[dict]) -> None:
    """Accumulate ``values`` into ``sink["breakdown"][group]``; numbers add, others overwrite."""
    if sink is None or not isinstance(values, dict):
        return
    target = sink.setdefault("breakdown", {}).setdefault(group, {})
    for key, value in values.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            target[key] = int(target.get(key, 0) or 0) + int(value)
        elif value is not None:
            target[key] = value


def merge_breakdown(into: dict, other: Optional[dict]) -> dict:
    """Add one ``{group: {key: ms}}`` breakdown into another (in place)."""
    for group, values in (other or {}).items():
        add_breakdown({"breakdown": into}, group, values)
    return into


def context_duration(durations: dict, breakdown: Optional[dict] = None) -> int:
    """Wall time of the context builders. The technical-context top-up runs inside
    the metadata builder, so it is counted once (in metadata), not twice."""
    d = durations or {}
    topup = ((breakdown or {}).get("technical") or {}).get("topup", 0)
    total = sum(int(d.get(k) or 0) for k in ("memory_context", "technical_context", "metadata_context"))
    return max(total - int(topup or 0), 0)


def context_breakdown(durations: dict, breakdown: Optional[dict]) -> dict:
    """``{"memory": {"total", ...}, "metadata": {...}, "technical": {...}}`` with the
    groups that ran (a group is left out when it has neither a total nor parts)."""
    out: Dict[str, dict] = {}
    for group in BREAKDOWN_GROUPS:
        parts = dict((breakdown or {}).get(group) or {})
        total = int((durations or {}).get(_GROUP_TOTAL_KEY[group]) or 0)
        if total or parts:
            out[group] = {"total": total, **parts}
    return out


def step_timings(durations: dict, breakdown: Optional[dict] = None) -> dict:
    """The per-step timings of a SQL generation run (ms), zero steps left out."""
    d = durations or {}
    values = {
        "identify_concept": d.get("IdentifyTimbrConceptChain"),
        "context": context_duration(d, breakdown),
        "sql_llm": d.get("sql_llm"),
        "reasoning": d.get("reasoning"),
        "validate": d.get("validate_sql"),
        "execute_query": d.get("execute_query"),
    }
    return {k: int(v) for k, v in values.items() if isinstance(v, (int, float)) and v}


def sql_trace_output(chain_ctx: dict, include_breakdown: bool = True) -> dict:
    """Trace ``chain_output`` additions for a SQL-generating chain, read from the
    chain_context the chain returns (so the two always match). The execute chain
    leaves the breakdown out: its ContextBuilderStep row carries it."""
    try:
        reasoning = chain_ctx.get("reasoning") or {}
        durations = chain_ctx.get("duration") or {}
        breakdown = chain_ctx.get("duration_breakdown")
        out = {
            "build_path_reason": reasoning.get("build_path_reason"),
            "generate_sql_reasons": reasoning.get("generate_sql_reasons"),
            "timings": step_timings(durations, breakdown),
            "breakdown": context_breakdown(durations, breakdown) if include_breakdown else None,
        }
        return {k: v for k, v in out.items() if v}
    except Exception:
        return {}


def _scope_line(build_path_reason: Optional[str]) -> Optional[str]:
    text = (build_path_reason or "").replace("**", "").strip()
    if text.startswith("Looked for "):
        text = text[len("Looked for "):]
    return text or None


def combined_sql_reason(
    build_path_reason: Optional[str],
    reasons: Optional[list],
    notes: Optional[list] = None,
) -> Optional[str]:
    """All the reasoning of one SQL generation as plain text, one labelled line per
    step, for the history ``generate_sql_reason``. None when there is nothing to say.

        Scope: ...            the planner's plan summary
        Approach: ...         the first generation's reason
        Self-review: ...      each reasoning step
        Refined: ...          each regeneration after a validation error
        Broadened search: ... each later generation (a retry after no results)
        Note: ...             notes appended to the final reason

    A label that appears more than once is numbered ("Self-review 1:", ...).
    """
    try:
        entries = []
        scope = _scope_line(build_path_reason)
        if scope:
            entries.append(("Scope", scope))
        seen_first = False
        for item in reasons or []:
            if not isinstance(item, dict) or not item.get("reason"):
                continue
            step = str(item.get("step") or "")
            label = None
            if step == "generate_sql":
                label = "Broadened search" if seen_first else "Approach"
                seen_first = True
            else:
                for prefix, name in _STEP_LABELS:
                    if step.startswith(prefix):
                        label = name
            if label:
                entries.append((label, str(item["reason"]).strip()))
        for note in notes or []:
            if note:
                entries.append(("Note", str(note).strip()))
        if not entries:
            return None

        counts: Dict[str, int] = {}
        for label, _ in entries:
            counts[label] = counts.get(label, 0) + 1
        seen: Dict[str, int] = {}
        lines = []
        for label, text in entries:
            if counts[label] > 1:
                seen[label] = seen.get(label, 0) + 1
                label = f"{label} {seen[label]}"
            lines.append(f"{label}: {text}")
        return "\n".join(lines)
    except Exception:
        return None


def history_sql_reason(reasoning: Optional[dict]) -> Optional[str]:
    """The history ``generate_sql_reason``: every reason of the run, labelled (see
    ``combined_sql_reason``), plus the notes appended to the final reason. None
    when there is nothing to combine (the caller keeps its old value)."""
    try:
        reasoning = reasoning or {}
        from .timbr_llm_utils import _QUERY_ADJUSTED_NOTE
        from ..langchain.execute_timbr_query_chain import _RELAXED_RETRY_NOTE

        final = reasoning.get("generate_sql_reason") or ""
        # The notes are written for the answer LLM; history gets a plain version.
        business_notes = {
            _QUERY_ADJUSTED_NOTE: "The query was adjusted after validation.",
            _RELAXED_RETRY_NOTE: "The first query returned no rows; this result comes from a broader match.",
        }
        notes = [text for note, text in business_notes.items() if note and note in final]
        return combined_sql_reason(
            reasoning.get("build_path_reason"), reasoning.get("generate_sql_reasons"), notes,
        )
    except Exception:
        return None
