"""
tools.py — LangChain tools for the Data Card Agent.

Design principles:
- Reads are lazy: never load the full document; fetch by section or field path.
- Writes are surgical: one field at a time, with automatic backup.
- The documentation explanation tool is always available to the agent.
- History/feedback is appended to the JSON itself.
"""

import re
import json
import time
import datetime
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from src.curatedata.llm.card_filler_agent.documentation_explanations import FIELD_EXPLANATIONS

# ── Internal helpers ─────────────────────────────────────────────────────────

_doc_path: Path | None = None   # set by init_tools()
_doc_cache: dict | None = None  # in-memory working copy
_doc_report: str | None = None  # dataset statistics report (JSON string)


def init_tools(path: str, statistics_report: str | None) -> None:
    """Call this once at startup to point the tools at your JSON file."""
    global _doc_path, _doc_cache, _doc_report
    _doc_path = Path(path)
    _doc_cache = None
    _doc_report = statistics_report


def _load() -> dict:
    global _doc_cache
    if _doc_cache is None:
        _doc_cache = json.loads(_doc_path.read_text(encoding="utf-8"))
    return _doc_cache


def _save() -> None:
    print("Saving updated Data Card to disk...")
    _doc_path.write_text(
        json.dumps(_doc_cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _parse_segment(segment: str):
    """Parse 'foo[0]' into ('foo', 0) or 'foo' into ('foo', None)."""
    match = re.match(r'^([^\[]+)(\[(\d+)\])?$', segment)
    if not match:
        raise ValueError(f"Invalid path segment: {segment!r}")
    key = match.group(1)
    index = int(match.group(3)) if match.group(3) is not None else None
    return key, index


def _get_by_path(doc: dict, path: str):
    segments = path.split(".")
    node = doc
    for segment in segments:
        key, index = _parse_segment(segment)
        node = node[key]
        if index is not None:
            node = node[index]
    return node


def _set_by_path(doc: dict, path: str, value) -> None:
    segments = path.split(".")
    node = doc

    # Walk to the parent of the final segment
    for segment in segments[:-1]:
        key, index = _parse_segment(segment)
        node = node[key]
        if index is not None:
            node = node[index]

    # Set on the final segment
    last_key, last_index = _parse_segment(segments[-1])
    if last_index is not None:
        node[last_key][last_index] = value
    else:
        node[last_key] = value 

# ── Tools ────────────────────────────────────────────────────────────────────

@tool
def list_card_sections(dummy: str = "") -> str:
    """
    Returns the top-level section names of the Data Card JSON.
    Always call this first to orient yourself before fetching anything else.
    Input: ignored (pass empty string).
    """
    doc = _load()
    sections = list(doc.keys())
    return json.dumps({"sections": sections})


@tool
def get_card_section(section: str) -> str:
    """
    Returns the full content of one top-level section of the Data Card.
    Use list_card_sections first to know valid section names.
    Input: the exact top-level key, e.g. 'overview'.
    """
    doc = _load()
    if section not in doc:
        return json.dumps({"error": f"Section '{section}' not found.",
                           "available": list(doc.keys())})
    return json.dumps({section: doc[section]}, separators=(',', ':'), ensure_ascii=False)


@tool
def get_card_field(field_path: str) -> str:
    """
    Returns the value of a single field using a dot-separated path.
    Examples: 'summary.dataset_name', 'dataset_overview.data_subjects'.
    Use this for targeted reads instead of loading a whole section.
    """
    doc = _load()
    try:
        value = _get_by_path(doc, field_path)
        return json.dumps(
            {"path": field_path, "value": value},
            separators=(',', ':'),
            ensure_ascii=False
        )
    except KeyError as e:
        return json.dumps({"error": str(e), "path": field_path})


@tool
def search_card(query: str) -> str:
    """
    Searches all string values in the Data Card for the given keyword/phrase.
    Returns every JSON path where the query appears (case-insensitive).
    Use this to find all places where a term, name, or value is referenced —
    essential for detecting inconsistencies that span multiple sections.
    Input: a keyword or short phrase to search for.
    """
    doc = _load()
    query_lower = query.lower()
    matches = []

    def _recurse(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _recurse(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _recurse(item, f"{path}[{i}]")
        elif isinstance(node, str) and query_lower in node.lower():
            matches.append({"path": path, "value": node})

    _recurse(doc, "")
    if not matches:
        return json.dumps({"query": query, "matches": [],
                           "message": "No occurrences found."})
    return json.dumps({"query": query, "match_count": len(matches),
                       "matches": matches}, indent=2, ensure_ascii=False)


@tool
def get_all_field_names(dummy: str = "") -> str:
    """
    Returns every field path present in the Data Card as a flat list.
    Use this to find fields that might refer to the same concept under
    different names — a key step in inconsistency detection.
    Input: ignored (pass empty string).
    """
    doc = _load()
    paths = []

    def _recurse(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                child_path = f"{path}.{k}" if path else k
                paths.append(child_path)
                _recurse(v, child_path)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _recurse(item, f"{path}[{i}]")

    _recurse(doc, "")
    return json.dumps({"total_paths": len(paths), "paths": paths})


@tool
def set_card_field(path: str, value, reason: str) -> str:
    """
    Sets the value of a single field in the Data Card and saves the file.
    Input must be:
      - path: dot-separated field path (e.g. "overview.summary")
      - value: the new value to set (any JSON type)
      - reason: brief explanation of why this change is being made
    Example input:
      {
        "path": "summary.dataset_description",
        "value": "A dataset of...",
        "reason": "Field was empty"
      }

    IMPORTANT: Only call this after explaining your reasoning in the conversation.
    One call per field — do not batch multiple writes into one call.
    """
    doc = _load()

    # Record the old value for the changelog
    try:
        old_value = _get_by_path(doc, path)
    except KeyError:
        old_value = "<field did not exist>"

    _set_by_path(doc, path, value)
    _save()

    return json.dumps({
        "status": "ok",
        "path": path,
        "old_value": old_value,
        "new_value": value,
        "reason": reason,
    }, ensure_ascii=False)


@tool
def flag_inconsistency(
    locations: list,
    description: str,
    proposed_resolution: str,
    confidence: str = "medium"
) -> str:
    """
    Records an inconsistency found in the Data Card without making any change.
    Use this when you find a contradiction between two or more parts of the card
    but want to flag it for human review rather than auto-correcting.
    Input must be:
      - locations: list of JSON paths involved in the inconsistency
      - description: what the conflict is
      - proposed_resolution: your recommended fix
      - confidence: "high", "medium", or "low"
    """
    doc = _load()
    flags = doc.setdefault("inconsistency_flags", [])
    entry = {
        "flagged_at": datetime.date.fromtimestamp(time.time()).isoformat() + "Z",
        "locations": locations,
        "description": description,
        "proposed_resolution": proposed_resolution,
        "confidence": confidence,
        "status": "open",
    }
    flags.append(entry)
    _save()
    return json.dumps({"status": "flagged", "entry": entry}, ensure_ascii=False)

@tool
def get_documentation_explanation(field_path: str) -> str:
    """
    Use ONCE per field, only when the field name is ambiguous.
    Returns the official guidance for what a given field should contain,
    based on the Google Data Cards Playbook <info:--> blocks.
    Use this whenever you are unsure what a field is supposed to hold
    before deciding whether to fill it or flag it.
    Input: a dot-separated field path, e.g. 'summary.dataset_description' or
           'dataset_overview.data_subjects'.
    Supports partial matches — e.g. 'authorship.publishers' will return guidance
    for all publishers sub-keys.
    """
    if field_path.startswith("transformations.breakdown"):
        parts = field_path.split(".")
        field_path = ".".join(parts[:2] + parts[3:])

    exact = FIELD_EXPLANATIONS.get(field_path)
    if exact:
        return json.dumps({"path": field_path, "guidance": exact})

    # Partial match: return all keys that start with the query path
    partial = {k: v for k, v in FIELD_EXPLANATIONS.items()
               if k.startswith(field_path)}
    if partial:
        return json.dumps({"path": field_path, "partial_matches": partial},
                          indent=2, ensure_ascii=False)

    return json.dumps({
        "path": field_path,
        "guidance": None,
        "message": (
            "No specific guidance found for this path. "
            "Check the Google Data Cards Playbook for reference."
        ),
    })


@tool
def get_statistics(dummy: str = "") -> str:
    """
    Returns the statistics report generated by ydata-profiling as a JSON string.
    Input: empty (ignored)
    """
    if not _doc_report:
        return json.dumps({"error": "Statistics report not initialized."})
    return _doc_report


@tool
def get_feedback_history(dummy: str = "") -> str:
    """
    Returns the full feedback log from previous agent sessions.
    Always call this at the start of a session — past user corrections
    are ground truth and must not be repeated or reversed.
    Input: ignored (pass empty string).
    """
    doc = _load()
    log = doc.get("feedback_log", [])
    if not log:
        return json.dumps({"feedback_log": [],
                           "message": "No previous feedback recorded."})
    return json.dumps({"entry_count": len(log), "feedback_log": log},
                      indent=2, ensure_ascii=False)


@tool
def add_feedback(feedback: str, affected_paths: list, action_taken: str) -> str:
    """
    Appends a user feedback entry to the feedback log in the Data Card.
    Call this after the user reviews and comments on the agent's output
    so future sessions can learn from it.
    Input must be a JSON string with keys:
      - "feedback": the user's comment or correction
      - "affected_paths": list of field paths the feedback relates to (optional)
      - "action_taken": what the agent did in response (optional)
    """
    doc = _load()
    log = doc.setdefault("feedback_log", [])
    entry = {
        "timestamp": datetime.date.fromtimestamp(time.time()).isoformat() + "Z",
        "feedback": feedback,
        "affected_paths": ",".join(affected_paths),
        "action_taken": action_taken,
    }
    log.append(entry)
    _save()
    return json.dumps({"status": "ok", "entry": entry}, ensure_ascii=False)


# ── Tool registry ─────────────────────────────────────────────────────────────

ALL_TOOLS = [
    list_card_sections,
    get_card_section,
    get_card_field,
    search_card,
    get_all_field_names,
    set_card_field,
    flag_inconsistency,
    get_documentation_explanation,
    get_statistics,
    get_feedback_history,
    add_feedback,
]
