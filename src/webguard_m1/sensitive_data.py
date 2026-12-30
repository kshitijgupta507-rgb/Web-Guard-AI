"""Step 6: Sensitive-data detector (regex + spaCy NER).

Identifies data classes inside text segments—such as email addresses,
identifiers, person names, organizations, locations, dates/times, and
``unknown``—without returning or logging any raw sensitive values.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

import spacy
from spacy.language import Language

from webguard_m1.classifier import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

# Regex patterns for structured sensitive fields (never logged verbatim)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IDENTIFIER_RES = [
    # Prefixed codes such as STU-2026-0412, AW-12345678, P-123456, EMP-9021
    re.compile(r"\b[A-Z]{1,6}-\d{2,}(?:-[A-Z0-9]{2,})*\b"),
    # Dash-grouped numeric identifiers such as 123-1234-1234 or 555-0199
    re.compile(r"\b\d{3,4}-\d{3,4}(?:-\d{3,4})?\b"),
    # Labeled identifiers such as "student ID 982341" or "account number: AB12345"
    re.compile(
        r"\b(?:student|employee|account|order|case|policy|user|member|reference|ref|badge|card|pin|id|token)"
        r"(?:\s+(?:id|no|num|number|code|#))?\s*[:#-]?\s*[A-Za-z0-9][A-Za-z0-9-]{4,}\b",
        re.IGNORECASE,
    ),
    # Standalone numeric IDs with 6+ digits
    re.compile(r"\b\d{6,}\b"),
]
# Ambiguous mixed alphanumeric strings that cannot be confidently typed -> unknown
_UNKNOWN_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{6,}\b")

# Mapping from spaCy NER labels to approved WebGuard AI data classes
_SPACY_LABEL_MAP = {
    "PERSON": "person_name",
    "ORG": "organization",
    "GPE": "location",
    "LOC": "location",
    "FAC": "location",
    "DATE": "date_or_time",
    "TIME": "date_or_time",
}
# Generic numeric/prose labels ignored to avoid noisy false alarms
_IGNORED_SPACY_LABELS = {"CARDINAL", "ORDINAL"}

_NLP_CACHE: dict[str, Language] = {}


def load_spacy_model(model_name: str | None = None, config_path: Path = DEFAULT_CONFIG_PATH) -> Language:
    """Load and cache the configured spaCy model."""
    if model_name is None:
        config = load_config(config_path)
        model_name = str(config.get("sensitive_data", {}).get("spacy_model", "en_core_web_sm"))
    if model_name not in _NLP_CACHE:
        _NLP_CACHE[model_name] = spacy.load(model_name)
    return _NLP_CACHE[model_name]


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < o_end and end > o_start for o_start, o_end in occupied)


def detect_sensitive_data(
    text: Any,
    source_id: str = "unspecified",
    *,
    nlp: Language | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Classify sensitive data types present in ``text`` without exposing raw values.

    Returns:
        Dict matching the approved schema:
        ``source_id``, ``data_classes`` (sorted unique list), ``counts``, ``has_unknown``.
    """
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("'source_id' must be a non-empty string.")
    clean_source_id = source_id.strip()

    # Non-string or empty/unparseable content is conservatively flagged as unknown
    if not isinstance(text, str) or not text.strip():
        result = {
            "source_id": clean_source_id,
            "data_classes": ["unknown"],
            "counts": {"unknown": 1},
            "has_unknown": True,
        }
        logger.info(
            "sensitive_data_scan source_id=%s classes=%s counts=%s",
            clean_source_id,
            result["data_classes"],
            result["counts"],
        )
        return result

    if nlp is None:
        nlp = load_spacy_model(config_path=config_path)

    occupied: list[tuple[int, int]] = []
    counts: Counter[str] = Counter()

    # 1. Regex pass: email addresses first (highest specificity)
    for match in _EMAIL_RE.finditer(text):
        span = (match.start(), match.end())
        if not _overlaps(span, occupied):
            occupied.append(span)
            counts["email_address"] += 1

    # 2. Regex pass: identifiers (skip overlaps with emails or prior IDs)
    for pattern in _IDENTIFIER_RES:
        for match in pattern.finditer(text):
            span = (match.start(), match.end())
            if not _overlaps(span, occupied):
                occupied.append(span)
                counts["identifier"] += 1

    # 3. spaCy NER pass: names, organizations, locations, dates/times, or unknown
    doc = nlp(text)
    for ent in doc.ents:
        span = (ent.start_char, ent.end_char)
        if _overlaps(span, occupied):
            continue
        if ent.label_ in _IGNORED_SPACY_LABELS:
            continue
        data_class = _SPACY_LABEL_MAP.get(ent.label_, "unknown")
        occupied.append(span)
        counts[data_class] += 1

    # 4. Ambiguous mixed alphanumeric tokens not captured above -> unknown
    for match in _UNKNOWN_TOKEN_RE.finditer(text):
        span = (match.start(), match.end())
        if not _overlaps(span, occupied):
            occupied.append(span)
            counts["unknown"] += 1

    data_classes = sorted(counts.keys())
    counts_dict = {cls: int(counts[cls]) for cls in data_classes}
    result = {
        "source_id": clean_source_id,
        "data_classes": data_classes,
        "counts": counts_dict,
        "has_unknown": "unknown" in counts_dict,
    }

    # Security invariant: log ONLY metadata (source_id, classes, integer counts)
    logger.info(
        "sensitive_data_scan source_id=%s classes=%s counts=%s",
        clean_source_id,
        result["data_classes"],
        result["counts"],
    )
    return result


def detect_segments(
    segments: list[dict[str, Any]],
    *,
    nlp: Language | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> list[dict[str, Any]]:
    """Run sensitive-data detection across a list of ``{'source_id', 'text'}`` segments."""
    if not isinstance(segments, list):
        raise ValueError("'segments' must be a list.")
    if nlp is None:
        nlp = load_spacy_model(config_path=config_path)

    outputs: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            raise ValueError(f"Segment at index {idx} must be a dict.")
        outputs.append(
            detect_sensitive_data(
                seg.get("text"),
                source_id=str(seg.get("source_id", f"segment_{idx}")),
                nlp=nlp,
                config_path=config_path,
            )
        )
    return outputs


if __name__ == "__main__":
    demo = (
        "Please ask Priya Sharma at Northbridge University in London to send "
        "student ID STU-2026-0412 to priya.sharma@example.edu by 30 March. "
        "Unclassified code: X9k2mPq7."
    )
    print(json.dumps(detect_sensitive_data(demo, source_id="demo_email_01"), indent=2))
