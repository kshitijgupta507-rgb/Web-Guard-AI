"""Tests for Step 6: sensitive-data detector (no raw values returned or logged)."""

import json
import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from webguard_m1.sensitive_data import detect_segments, detect_sensitive_data  # noqa: E402


def test_detects_email_identifier_and_ner_entities_without_raw_values(caplog):
    raw_name = "Priya Sharma"
    raw_email = "priya.sharma@example.edu"
    raw_id = "STU-2026-0412"
    raw_city = "London"
    text = (
        f"Please ask {raw_name} in {raw_city} to send student ID {raw_id} "
        f"to {raw_email} by 30 March."
    )

    with caplog.at_level(logging.INFO):
        result = detect_sensitive_data(text, source_id="email_001_body")

    assert result["source_id"] == "email_001_body"
    assert "email_address" in result["data_classes"]
    assert "identifier" in result["data_classes"]
    assert "person_name" in result["data_classes"]
    assert result["counts"]["email_address"] == 1
    assert result["counts"]["identifier"] >= 1
    assert result["has_unknown"] is False

    # Strict privacy invariant: raw values must NEVER appear in output or logs
    serialized_output = json.dumps(result)
    combined_logs = " ".join(rec.getMessage() for rec in caplog.records)
    for secret_val in (raw_name, raw_email, raw_id, raw_city, "30 March"):
        assert secret_val not in serialized_output
        assert secret_val not in combined_logs


def test_detects_unknown_for_ambiguous_token_and_empty_input(caplog):
    token = "X9k2mPq7"
    with caplog.at_level(logging.INFO):
        res_token = detect_sensitive_data(f"Reference token note: {token}", source_id="s_tok")
    assert "unknown" in res_token["data_classes"]
    assert res_token["has_unknown"] is True
    assert token not in json.dumps(res_token)
    assert token not in " ".join(rec.getMessage() for rec in caplog.records)

    res_empty = detect_sensitive_data("   ", source_id="s_empty")
    assert res_empty["data_classes"] == ["unknown"]
    assert res_empty["has_unknown"] is True

    res_bad_type = detect_sensitive_data(None, source_id="s_none")
    assert res_bad_type["data_classes"] == ["unknown"]
    assert res_bad_type["has_unknown"] is True


def test_detects_clean_text_with_no_sensitive_classes():
    result = detect_sensitive_data("The reading room is quiet.", source_id="s_clean")
    assert result["data_classes"] == []
    assert result["counts"] == {}
    assert result["has_unknown"] is False


def test_detect_segments_batch_and_validation():
    outputs = detect_segments([
        {"source_id": "a", "text": "Contact helpdesk@example.org for details."},
        {"source_id": "b", "text": "Account number 123-1234-1234 updated."},
    ])
    assert [o["source_id"] for o in outputs] == ["a", "b"]
    assert "email_address" in outputs[0]["data_classes"]
    assert "identifier" in outputs[1]["data_classes"]

    with pytest.raises(ValueError):
        detect_sensitive_data("hello", source_id="")
    with pytest.raises(ValueError):
        detect_segments("not-a-list")  # type: ignore[arg-type]
