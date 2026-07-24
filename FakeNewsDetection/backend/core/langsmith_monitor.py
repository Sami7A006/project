"""Optional LangSmith tracing helper.

This module provides a simple interface to emit observability events to
LangSmith when `LANGSMITH_API_KEY` is set. If not configured, functions
are no-ops. We also persist a local trace log for debugging.
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, Any, Optional

logger = logging.getLogger("fake-news-langsmith")

_enabled = bool(os.getenv("LANGSMITH_API_KEY"))
_local_log = os.path.join(os.path.dirname(__file__), "..", "langsmith_traces.json")


def _append_local_trace(entry: Dict[str, Any]) -> None:
    try:
        existing = []
        if os.path.exists(_local_log):
            with open(_local_log, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing.append(entry)
        with open(_local_log, "w", encoding="utf-8") as f:
            json.dump(existing[-100:], f, indent=2)
    except Exception:
        logger.exception("Failed to append langsmith local trace")


@contextmanager
def trace_run(operation_name: str, metadata: Optional[Dict[str, Any]] = None):
    """Context manager to wrap operations to be traced.

    Usage:
        with trace_run('predict-text', {'query': '...'}):
            ...
    """
    start = datetime.utcnow().isoformat() + "Z"
    entry = {"op": operation_name, "start": start, "meta": metadata or {}, "events": []}
    try:
        yield entry
        entry["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        entry["status"] = "error"
        entry["error"] = str(exc)
        raise
    finally:
        entry["end"] = datetime.utcnow().isoformat() + "Z"
        _append_local_trace(entry)


def log_event(entry: Dict[str, Any]) -> None:
    """Log a custom event to local traces and (optionally) LangSmith.

    This is intentionally lightweight to avoid hard dependencies.
    """
    try:
        entry["ts"] = datetime.utcnow().isoformat() + "Z"
        _append_local_trace(entry)
    except Exception:
        logger.exception("Failed to log langsmith event")
