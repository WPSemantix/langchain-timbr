"""Bounded answer input: what the answer LLM reads from a query result.

Two limits are kept apart: the query limit (``max_limit``, rows the query
returns; the caller always gets all of them) and the answer limit (rows and
characters sent to the answer LLM). Notes are added only when they apply:

- the query hit its limit -> say the list is limited, never present the limit as the total;
- the LLM sees fewer rows than were returned -> say which rows it sees;
- it sees a sample of raw (not aggregated) rows -> column statistics over all returned rows.

When nothing is cut and the query was not limited, the result goes to the
prompt exactly as before. Every step fails safe: statistics are skipped on any
error, and the row/character cap has a plain fallback, so an unbounded result
never reaches the LLM.
"""
from collections import Counter
from decimal import Decimal
from typing import Any, Optional
import re

from .general import format_results_for_prompt, _coerce_results_to_rows

_DEFAULT_MAX_ROWS = 100
_DEFAULT_MAX_CHARS = 50_000
_TOP_VALUES = 5
_VALUE_CLIP = 60
_CUT_MARK = "\n...[cut to fit the answer limit]"

_NUMERIC_TEXT = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')
_ISO_DATE = re.compile(r'^\d{4}-\d{2}-\d{2}')
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_LINE_COMMENT = re.compile(r'--[^\n]*')
_BLOCK_COMMENT = re.compile(r'/\*.*?\*/', re.S)
_GROUP_BY = re.compile(r'\bgroup\s+by\b', re.I)
_MEASURE = re.compile(r'\bmeasure`?\s*\.', re.I)


def _limits(max_rows: Optional[int], max_chars: Optional[int]) -> tuple[int, int]:
    """Explicit values win; otherwise config (read per call), else the defaults."""
    try:
        from .. import config
        cfg_rows, cfg_chars = config.answer_prompt_max_rows, config.answer_prompt_max_chars
    except Exception:
        cfg_rows, cfg_chars = _DEFAULT_MAX_ROWS, _DEFAULT_MAX_CHARS
    rows = int(max_rows) if max_rows else int(cfg_rows or _DEFAULT_MAX_ROWS)
    chars = int(max_chars) if max_chars else int(cfg_chars or _DEFAULT_MAX_CHARS)
    return max(1, rows), max(1000, chars)


def is_aggregated_sql(sql: Optional[str]) -> bool:
    """True when the SQL aggregates (GROUP BY anywhere, or a Timbr measure).

    Unknown SQL counts as aggregated: statistics are skipped when unsure.
    """
    if not sql:
        return True
    text = _BLOCK_COMMENT.sub(' ', sql)
    text = _LINE_COMMENT.sub(' ', text)
    text = _STRING_LITERAL.sub("''", text)
    return bool(_GROUP_BY.search(text) or _MEASURE.search(text))


def _render(rows: list) -> str:
    out = format_results_for_prompt(rows)
    return out if isinstance(out, str) else str(out)


def _fmt_number(value: float) -> str:
    return format(value, '.15g')


def _clip(value: Any) -> str:
    text = str(value)
    return text if len(text) <= _VALUE_CLIP else text[:_VALUE_CLIP] + '...'


def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        return float(value)
    if isinstance(value, str) and _NUMERIC_TEXT.match(value.strip()):
        return float(value)
    return None


def _column_line(name: str, values: list) -> str:
    present = [v for v in values if v is not None and v != '']
    empty = len(values) - len(present)
    hashable = [v if isinstance(v, (str, int, float, bool, Decimal)) else str(v) for v in present]
    distinct = len(set(hashable))
    parts = [f"{len(values)} rows", f"{empty} empty", f"{distinct} distinct"]
    numbers = [_as_number(v) for v in present]
    if present and all(n is not None for n in numbers):
        total = sum(numbers)
        parts += [f"min {_fmt_number(min(numbers))}", f"max {_fmt_number(max(numbers))}",
                  f"sum {_fmt_number(total)}", f"avg {_fmt_number(total / len(numbers))}"]
    else:
        texts = [str(v) for v in present]
        if texts and all(_ISO_DATE.match(t) for t in texts):
            parts += [f"earliest {min(texts)}", f"latest {max(texts)}"]
        top = Counter(hashable).most_common(_TOP_VALUES) if distinct < len(present) else []
        if top:
            parts.append("top: " + ", ".join(f"'{_clip(v)}' ({c})" for v, c in top))
    return f"- {name}: " + ", ".join(parts)


def _statistics(rows: list, budget: int) -> str:
    """Per-column statistics over all rows, or '' when rows are not dicts."""
    if not rows or not all(isinstance(r, dict) for r in rows):
        return ''
    columns = list(dict.fromkeys(k for r in rows for k in r))
    header = (f"Statistics over all {len(rows)} returned rows (they cover only these {len(rows)} rows; "
              f"a sum is the sum of these rows, not a total of all the data):")
    lines = [header]
    size = len(header)
    for col in columns:
        line = _column_line(str(col), [r.get(col) for r in rows])
        if size + len(line) + 1 > budget:
            lines.append(f"- ({len(columns) - len(lines) + 1} more columns not shown)")
            break
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines) if len(lines) > 1 else ''


def _fit_rows(rows: list, max_rows: int, budget: int) -> tuple[str, int]:
    """Render the first rows that fit both limits. Returns (text, rows shown)."""
    shown = rows[:max_rows]
    text = _render(shown)
    while len(text) > budget and len(shown) > 1:
        keep = max(1, min(len(shown) - 1, int(len(shown) * budget / len(text) * 0.95)))
        shown = shown[:keep]
        text = _render(shown)
    if len(text) > budget:
        # One row larger than the whole budget (very long cells).
        text = text[:max(0, budget - len(_CUT_MARK))] + _CUT_MARK
    return text, len(shown)


def build_answer_input(
    results: Any,
    sql: Optional[str] = None,
    is_truncated: bool = False,
    row_limit: Optional[int] = None,
    max_rows: Optional[int] = None,
    max_chars: Optional[int] = None,
) -> tuple[Any, str]:
    """Return ``(formatted_rows, extra_context)`` for the answer prompt.

    ``formatted_rows`` replaces the results in the prompt; ``extra_context`` is
    '' or the statistics block, to append to the additional context.
    """
    rows_cap, chars_cap = _limits(max_rows, max_chars)
    try:
        rows = _coerce_results_to_rows(results)
        if rows is None:
            text = results if isinstance(results, str) else str(results)
            if len(text) <= chars_cap:
                return format_results_for_prompt(results), ''
            return text[:chars_cap - len(_CUT_MARK)] + _CUT_MARK, ''

        limited = bool(is_truncated and row_limit)
        if not limited and len(rows) <= rows_cap:
            formatted = format_results_for_prompt(results)
            if len(formatted if isinstance(formatted, str) else str(formatted)) <= chars_cap:
                return formatted, ''

        notes = []
        if limited:
            notes.append(f"The query was limited to {row_limit} rows. Say the list is limited to {row_limit} "
                         f"rows; never present {row_limit} as the total.")

        stats = ''
        if len(rows) > rows_cap and not is_aggregated_sql(sql):
            try:
                stats = _statistics(rows, chars_cap // 5)
            except Exception:
                stats = ''

        budget = chars_cap - len(stats) - 300  # room for the notes
        text, shown = _fit_rows(rows, rows_cap, max(1000, budget))
        if shown < len(rows):
            notes.append(f"You see the first {shown} of the {len(rows)} returned rows, in the query's order.")
        return "\n".join(notes + [text]), stats
    except Exception:
        try:
            rows = _coerce_results_to_rows(results)
            text = str(rows[:rows_cap] if rows is not None else results)
        except Exception:
            text = ''
        return text[:chars_cap], ''
