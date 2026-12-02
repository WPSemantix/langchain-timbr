"""Classify query errors that no SQL rewrite can fix.

A permission denial or an unreachable server fails the same way whatever SQL
the model writes, so regenerating only burns LLM calls. These errors are
decided here, in code, from the HTTP status (when the transport kept it), the
exception type, or the error text. Anything not recognised returns None and is
treated as a query error, i.e. retried as before.
"""
from typing import Optional

import requests

PERMISSION = "permission"
INFRA = "infra"
NON_RETRYABLE = frozenset({PERMISSION, INFRA})

_PERMISSION_STATUS = {401, 403}
_INFRA_STATUS = {502, 503, 504}

# Timbr ("User doesn't have access to query Knowledge Graph schema") and the
# usual datasource wordings (Snowflake, Databricks, BigQuery, Postgres, ...).
_PERMISSION_TEXT = (
    "doesn't have access",
    "does not have access",
    "access denied",
    "permission denied",
    "permission_denied",
    "insufficient privileges",
    "not authorized",
    "unauthorized",
    "forbidden",
)
_INFRA_TEXT = (
    "connection reset",
    "connection aborted",
    "connection refused",
    "communication link failure",
    "timed out",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
)


class TimbrQueryError(Exception):
    """A non-200 Timbr query response.

    Same message as ``pytimbr_api``'s generic error, plus the HTTP status it drops.
    """

    def __init__(self, status_code: int, text: str):
        super().__init__(f"Error: {text}")
        self.status_code = status_code


def classify_error(err) -> Optional[str]:
    """Return PERMISSION, INFRA, or None (an ordinary query error)."""
    if err is None:
        return None
    status = getattr(err, "status_code", None)
    if status in _PERMISSION_STATUS:
        return PERMISSION
    if status in _INFRA_STATUS:
        return INFRA
    if isinstance(err, (requests.ConnectionError, requests.Timeout)):
        return INFRA
    text = str(err).lower()
    if any(p in text for p in _PERMISSION_TEXT):
        return PERMISSION
    if any(p in text for p in _INFRA_TEXT):
        return INFRA
    return None
